# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Delete in On Device on real folders, through the real listing: the model goes, everything else stays."""

import asyncio
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

from hub.services.models import account_access, local_inventory, local_model_actions as actions

REAL_GUARD = actions._load_state_blocks_delete
LLAMA = '{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}'
DIT_KEYS = (
    "noise_refiner.0.weight",
    "context_refiner.0.weight",
    "layers.0.weight",
    "cap_pad_token",
)
LORA_KEYS = ("lora_unet_blocks_0.lora_down.weight", "lora_unet_blocks_0.lora_up.weight")


def _gguf(arch = "llama"):
    key, value, name = b"general.architecture", arch.encode(), b"blk.0.weight"
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, 1, 1)
    out += struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value
    out += struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 4, 4, 0, 0)
    return bytes(out) + b"\0" * ((-len(out)) % 32 + 64)


def _safetensors(keys = ("model.embed_tokens.weight",)):
    header = {
        key: {"dtype": "F32", "shape": [2, 2], "data_offsets": [i * 16, i * 16 + 16]}
        for i, key in enumerate(keys)
    }
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * (16 * len(keys))


def _index(*files):
    return json.dumps({"weight_map": {f"layer.{i}": name for i, name in enumerate(files)}})


ST, DIT, LORA = _safetensors(), _safetensors(DIT_KEYS), _safetensors(LORA_KEYS)
CHAT = {"config.json": LLAMA, "tokenizer.json": "{}", "README.md": "card", "model.safetensors": ST}
COMMIT = "a" * 40 + "\netag\n1.0\n"
DIFFUSERS = {
    "model_index.json": '{"_class_name": "FluxPipeline", "transformer": ["diffusers", "T"], "text_encoder": ["transformers", "C"], "scheduler": ["diffusers", "S"]}',
    "README.md": "card",
    "LICENSE.md": "text",
    "transformer/config.json": "{}",
    "transformer/diffusion_pytorch_model.safetensors.index.json": _index(
        "diffusion_pytorch_model-00001-of-00001.safetensors"
    ),
    "transformer/diffusion_pytorch_model-00001-of-00001.safetensors": DIT,
    "text_encoder/config.json": "{}",
    "text_encoder/model.safetensors": ST,
    "scheduler/scheduler_config.json": "{}",
}
ADAPTER = {
    "adapter_config.json": '{"peft_type": "LORA", "base_model_name_or_path": "unsloth/x"}',
    "adapter_model.safetensors": ST,
    "tokenizer_config.json": "{}",
    "chat_template.jinja": "x",
}
CHECKPOINT = {
    **ADAPTER,
    "optimizer.pt": "x",
    "scheduler.pt": "x",
    "rng_state.pth": "x",
    "trainer_state.json": "{}",
    "training_args.bin": "x",
}

# name: (files, the row's path, what stays); None stands for a refusal that deletes nothing.
CASES = {
    "chat model folder": (CHAT, "m", ()),
    "chat model with images its card shows": (
        {
            **CHAT,
            "README.md": "![](assets/logo.png)",
            "assets/logo.png": "x",
            ".gitattributes": "x",
        },
        "m",
        (),
    ),
    "chat model and the result of its card's example": (
        {
            **CHAT,
            "README.md": 'image.save("result.png")\n![](https://huggingface.co/a/b/resolve/main/figures/a%20b.png)',
            "figures/a b.png": "x",
            "result.png": "mine",
        },
        "m",
        ("result.png",),
    ),
    "chat model and a note": ({**CHAT, "notes.txt": "mine"}, "m", ("notes.txt",)),
    "chat model and a dataset folder": (
        {**CHAT, "my_data/train.jsonl": "{}", "my_data/README.md": "mine"},
        "m",
        ("my_data/README.md", "my_data/train.jsonl"),
    ),
    "chat model and a second checkpoint": ({**CHAT, "other_model.safetensors": ST}, "m", None),
    "chat model and a second model's folder": (
        {**CHAT, **{f"older/{k}": v for k, v in CHAT.items()}},
        "m",
        None,
    ),
    "chat model and an image LoRA": (
        {**CHAT, "style.safetensors": LORA, "style.json": '{"kind": "diffusion-lora"}'},
        "m",
        ("style.json", "style.safetensors"),
    ),
    "one oddly named weights file": ({"config.json": LLAMA, "my-merge.safetensors": ST}, "m", ()),
    "weights an index names": (
        {
            "config.json": LLAMA,
            "model.safetensors.index.json": _index("part-a.safetensors", "part-b.safetensors"),
            "part-a.safetensors": ST,
            "part-b.safetensors": ST,
        },
        "m",
        (),
    ),
    "hub download with unusual files": (
        {
            **CHAT,
            "voices/anna.pt": "x",
            "extra.bin": "x",
            **{
                f".cache/huggingface/download/{n}.metadata": COMMIT
                for n in (*CHAT, "voices/anna.pt", "extra.bin")
            },
            ".cache/huggingface/.gitignore": "*",
        },
        "m",
        (),
    ),
    "two hub downloads in one folder": (
        {
            **CHAT,
            "flux.safetensors": DIT,
            **{f".cache/huggingface/download/{n}.metadata": COMMIT for n in CHAT},
            ".cache/huggingface/download/flux.safetensors.metadata": "b" * 40 + "\netag\n1.0\n",
        },
        "m",
        None,
    ),
    "diffusers folder": (DIFFUSERS, "m", ()),
    "diffusers folder and a workflow": (
        {**DIFFUSERS, "workflow.json": "{}"},
        "m",
        ("workflow.json",),
    ),
    "diffusers folder and a loose checkpoint": (
        {**DIFFUSERS, "flux1-dev.safetensors": DIT},
        "m",
        None,
    ),
    "LoRA folder": (ADAPTER, "m", ()),
    "training output": (
        {**ADAPTER, **{f"checkpoint-{n}/{k}": v for n in (30, 60) for k, v in CHECKPOINT.items()}},
        "m",
        (),
    ),
    "training output and my prompts": (
        {
            **ADAPTER,
            **{f"checkpoint-30/{k}": v for k, v in CHECKPOINT.items()},
            "checkpoint-30/prompts.txt": "mine",
        },
        "m",
        ("checkpoint-30/prompts.txt",),
    ),
    "GGUF folder": (
        {
            "x-Q4_K_M.gguf": _gguf(),
            "x-Q8_0.gguf": _gguf(),
            "mmproj-F16.gguf": _gguf("clip"),
            "README.md": "card",
            "config.json": "{}",
        },
        "m",
        (),
    ),
    "split GGUF folder": (
        {f"x-Q8_0-0000{i}-of-00002.gguf": _gguf() for i in (1, 2)},
        "m",
        (),
    ),
    "image GGUF beside a checkpoint, a LoRA and a workflow": (
        {
            "flux-2-klein-4b-Q4_K_M.gguf": _gguf("flux"),
            "z_image_turbo.safetensors": DIT,
            "my_style_lora.safetensors": LORA,
            "workflow.json": "{}",
            "README.md": "mine",
        },
        "m",
        ("README.md", "my_style_lora.safetensors", "workflow.json", "z_image_turbo.safetensors"),
    ),
    "single checkpoint in a project folder": (
        {"z_image_turbo.safetensors": DIT, "notes.md": "mine", "scripts/export.py": "mine"},
        "m",
        ("notes.md", "scripts/export.py"),
    ),
    "single checkpoint": (
        {"z_image_turbo.safetensors": DIT, "z_image_turbo.preview.png": "x"},
        "m",
        (),
    ),
    "file manager leftovers": (
        {**CHAT, ".DS_Store": "x", "._config.json": "x", "old/Thumbs.db": "x"},
        "m",
        (),
    ),
}


def _records(names, commit = COMMIT):
    return {f".cache/huggingface/download/{name}.metadata": commit for name in names}


# Files of a person whose names resemble a model's, beside a chat model; all of them stay.
LOOKALIKES = {
    "papers": ("license_keys.txt", "License renewal 2026.docx", "security_camera.mp4"),
    "scripts": ("processing_dataset.py", "modeling_notes.py"),
    "json": ("docs.index.json", "test_results.json", "vocab_french.txt"),
    "folders": ("original/train.json", "onnx/my_results.json", "10_cat/README.md", "10_cat/1.png"),
    "sidecars of other files": ("backup.zip", "backup.zip.sha256", "movie.mkv.incomplete"),
}
CASES |= {
    f"lookalike {name}": ({**CHAT, **dict.fromkeys(files, "{}")}, "m", tuple(sorted(files)))
    for name, files in LOOKALIKES.items()
}
CASES |= {
    "a LoRA keeps its preview": (
        {
            **CHAT,
            "s.safetensors": LORA,
            "s.json": '{"kind": "diffusion-lora"}',
            "s.preview.png": "x",
            "s.civitai.info": "x",
        },
        "m",
        ("s.civitai.info", "s.json", "s.preview.png", "s.safetensors"),
    ),
    "my picture beside one the card shows": (
        {**CHAT, "README.md": "![](img/logo.png)", "img/logo.png": "x", "img/me.png": "mine"},
        "m",
        ("img/me.png",),
    ),
    "code a config names": (
        {
            **CHAT,
            "config.json": '{"auto_map": {"AutoModel": "modeling_x.X"}}',
            "modeling_x.py": "from .helper_x import y",
            "helper_x.py": "y = 1",
        },
        "m",
        (),
    ),
    "a dataset downloaded into the model's folder": (
        {**CHAT, "data/train.json": "[]", "a.csv": "x", **_records(["data/train.json", "a.csv"])},
        "m",
        ("a.csv", "data/train.json"),
    ),
    "an adapter trained into its base model": ({**CHAT, **ADAPTER}, "m", None),
    "checkpoints trained into their base model": (
        {**CHAT, **{f"checkpoint-30/{k}": v for k, v in CHECKPOINT.items()}},
        "m",
        None,
    ),
    "full checkpoints trained into a downloaded model": (
        {**CHAT, **_records(CHAT), **{f"checkpoint-30/{k}": v for k, v in CHAT.items()}},
        "m",
        None,
    ),
    "a LoRA trained into a pipeline": (
        {**DIFFUSERS, "pytorch_lora_weights.safetensors": LORA},
        "m",
        None,
    ),
    "a voice added to a download": (
        {**CHAT, "voices/a.pt": "x", "voices/me.pt": "x", **_records([*CHAT, "voices/a.pt"])},
        "m",
        None,
    ),
}


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    """my-models is an added folder; nothing on this PC is scanned beside it."""
    root = tmp_path / "my-models"
    root.mkdir()
    empty = tmp_path / "models_dir"
    empty.mkdir()
    sources = local_inventory._LocalInventorySources(
        tmp_path / "hf", tmp_path / "legacy", tmp_path / "default", (), (), (), (), ()
    )
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: sources)
    monkeypatch.setattr(
        local_inventory,
        "list_scan_folders",
        lambda: [{"id": 1, "path": str(root), "recursive": False}],
    )
    monkeypatch.setattr(local_inventory, "_resolve_allowed_models_dir", lambda *_a: empty)
    monkeypatch.setattr(account_access, "require_installation_owner", lambda: None)
    monkeypatch.setattr(actions, "_load_state_blocks_delete", lambda _paths: None)
    return root


def _write(folder: Path, files: dict) -> None:
    for name, data in files.items():
        path = folder / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())


def _left(folder: Path) -> tuple:
    return tuple(
        sorted(
            os.path.relpath(os.path.join(at, name), folder).replace(os.sep, "/")
            for at, _dirs, names in os.walk(folder)
            for name in names
        )
    )


def _rows(path: Path):
    listing = asyncio.run(local_inventory.list_local_models_response())
    wanted = os.path.normcase(os.path.realpath(path))
    return [row for row in listing.models if os.path.normcase(os.path.realpath(row.path)) == wanted]


def _delete(path: Path, row_id = None):
    from hub.routes.inventory import delete_local_model
    return asyncio.run(delete_local_model(path = str(path), id = row_id, current_subject = "owner"))


def _plan(path: Path, row_id = None):
    from hub.routes.inventory import local_delete_plan
    return asyncio.run(local_delete_plan(path = str(path), id = row_id, current_subject = "owner"))


@pytest.mark.parametrize("name", CASES)
def test_delete_takes_the_model_and_nothing_else(shelf, name):
    files, at, stays = CASES[name]
    _write(shelf / "m", files)
    _write(shelf / "neighbour", CHAT)
    before = _left(shelf / "m")
    rows = _rows(shelf / at)
    assert rows, "the folder is not listed"
    row = rows[0]
    plan = _plan(row.path, row.inventory_id)
    if stays is None:
        with pytest.raises(HTTPException) as caught:
            _delete(row.path, row.inventory_id)
        assert caught.value.status_code == 409
        assert caught.value.detail == plan.refusal
        assert _left(shelf / "m") == before
    else:
        _delete(row.path, row.inventory_id)
        assert _left(shelf / "m") == stays
        assert (shelf / "m").exists() == bool(stays)
        assert plan.refusal is None
        assert (plan.file_count, plan.kept_count) == (len(before) - len(stays), len(stays))
        assert plan.size_bytes > 0 and set(plan.kept) <= set(stays)
    assert _left(shelf / "neighbour") == tuple(sorted(CHAT))
    assert shelf.is_dir()


@pytest.mark.parametrize(
    "deleted, stays", [("gguf", tuple(sorted(CHAT))), ("safetensors", ("x-Q4_K_M.gguf",))]
)
def test_two_formats_in_one_folder_are_deleted_one_at_a_time(shelf, deleted, stays):
    _write(shelf / "m", {**CHAT, "x-Q4_K_M.gguf": _gguf()})
    rows = {row.model_format: row for row in _rows(shelf / "m")}
    assert set(rows) == {"gguf", "safetensors"}
    _delete(shelf / "m", rows[deleted].inventory_id)
    assert _left(shelf / "m") == stays


def test_two_formats_go_together_when_only_the_path_is_named(shelf):
    _write(shelf / "m", {**CHAT, "x-Q4_K_M.gguf": _gguf(), "notes.txt": "mine"})
    _delete(shelf / "m")
    assert _left(shelf / "m") == ("notes.txt",)


def test_one_of_two_sizes_beside_each_other_goes(shelf):
    _write(shelf, {"x-Q4_K_M.gguf": _gguf(), "y-Q4_K_M.gguf": _gguf()})
    assert _rows(shelf / "x-Q4_K_M.gguf")
    _delete(shelf / "x-Q4_K_M.gguf")
    assert _left(shelf) == ("y-Q4_K_M.gguf",)


def test_the_last_file_of_a_role_folder_leaves_the_folder(shelf):
    from hub.utils.comfy_models import comfy_layout

    checkpoint = shelf / "models" / "diffusion_models" / "z_image_turbo.safetensors"
    _write(shelf, {"models/diffusion_models/z_image_turbo.safetensors": DIT})
    (shelf / "models" / "vae").mkdir()
    assert _rows(checkpoint)
    _delete(checkpoint)
    assert not checkpoint.exists() and checkpoint.parent.is_dir()
    assert comfy_layout(shelf) is not None


def _link(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)], check = True, capture_output = True
        )
    else:
        link.symlink_to(target, target_is_directory = True)


def test_a_linked_folder_inside_a_model_is_never_entered(shelf, tmp_path):
    outside = tmp_path / "datasets"
    _write(outside, {"train.jsonl": "{}", "model.safetensors": ST})
    _write(shelf / "m", CHAT)
    _link(shelf / "m" / "data", outside)
    _delete(shelf / "m")
    assert _left(outside) == ("model.safetensors", "train.jsonl")
    assert os.listdir(shelf / "m") == ["data"]


def test_a_linked_component_loses_the_link_only(shelf, tmp_path):
    shared = tmp_path / "shared_encoder"
    _write(shared, {"config.json": "{}", "model.safetensors": ST})
    _write(shelf / "m", {k: v for k, v in DIFFUSERS.items() if not k.startswith("text_encoder/")})
    _link(shelf / "m" / "text_encoder", shared)
    _delete(shelf / "m")
    assert not (shelf / "m").exists()
    assert _left(shared) == ("config.json", "model.safetensors")


def test_a_linked_model_folder_loses_the_link_only(shelf, tmp_path):
    real = tmp_path / "elsewhere"
    _write(real, CHAT)
    _link(shelf / "m", real)
    from hub.services.models import local_model_files

    plan = local_model_files.plan_delete(shelf / "m", {"safetensors"})
    local_model_files.carry_out(plan)
    assert not os.path.lexists(shelf / "m")
    assert _left(real) == tuple(sorted(CHAT))


def test_an_unreadable_folder_deletes_nothing(shelf, monkeypatch):
    from hub.services.models import local_model_files as files

    _write(shelf / "m", {**CHAT, "private/diary.txt": "mine"})
    real = os.scandir

    def denied(path = "."):
        if str(path).endswith("private"):
            raise PermissionError(13, "denied")
        return real(path)

    with monkeypatch.context() as patch:
        patch.setattr(files.os, "scandir", denied)
        with pytest.raises(OSError):
            files.plan_delete(shelf / "m", {"safetensors"})
    assert len(_left(shelf / "m")) == len(CHAT) + 1


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows path length and letter case")
def test_long_and_differently_cased_windows_paths(shelf):
    deep = "checkpoint-30/" + "/".join(["global_step30"] + ["p" * 60] * 4)
    root = "\\\\?\\" + str(shelf / "m")
    os.makedirs(os.path.join(root, *deep.split("/")))
    with open(
        os.path.join(root, *deep.split("/"), "zero_pp_rank_0_mp_rank_00_optim_states.pt"), "wb"
    ) as f:
        f.write(b"x")
    _write(shelf / "m", ADAPTER)
    _delete(Path(str(shelf / "m").upper()))
    assert not (shelf / "m").exists()


def test_no_empty_folder_stays_beside_a_kept_file(shelf):
    _write(shelf / "m", {**CHAT, "notes.txt": "mine", **_records(CHAT)})
    _delete(shelf / "m")
    assert os.listdir(shelf / "m") == ["notes.txt"]


HUB = "https://huggingface.co/a/b"


@pytest.mark.parametrize(
    "remotes, stays",
    [
        ((HUB,), ()),
        (("https://example.com/me/project",), None),
        (("https://github.com/me/project", HUB), None),
        (("https://huggingface.co/datasets/a/b",), None),
    ],
)
def test_a_git_clone_from_the_hub_goes_whole(shelf, remotes, stays):
    files = {**CHAT, "extra.bin": "x", "voices/anna.pt": "x", "notes about it.md": "x"}
    _write(shelf / "m", files)

    def git(*args):
        subprocess.run(["git", "-C", str(shelf / "m"), *args], check = True, capture_output = True)

    git("init")
    for number, remote in enumerate(remotes):
        git("remote", "add", f"r{number}", remote)
    git("add", ".")
    if stays is None:
        with pytest.raises(HTTPException) as caught:
            _delete(shelf / "m")
        assert caught.value.status_code == 409
        assert set(files) <= set(_left(shelf / "m"))
    else:
        _delete(shelf / "m")
        assert not (shelf / "m").exists()


def _scan_also(monkeypatch, **dirs) -> None:
    sources = local_inventory._local_inventory_sources()._replace(
        **{k: v or () for k, v in dirs.items()}
    )
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: sources)


@pytest.mark.parametrize(
    "source, at", [("models_dir", "m"), ("lmstudio", "owner/m"), ("omlx", "owner/m")]
)
def test_every_other_place_keeps_what_is_not_the_model(shelf, tmp_path, monkeypatch, source, at):
    root = tmp_path / ("models_dir" if source == "models_dir" else f"{source}_store")
    _scan_also(
        monkeypatch,
        lm_dirs = source == "lmstudio" and (root,),
        omlx_dirs = source == "omlx" and (root,),
    )
    _write(root / at, {**CHAT, "notes.txt": "mine"})
    rows = _rows(root / at)
    assert [row.source for row in rows] == [source]
    _delete(root / at, rows[0].inventory_id)
    assert _left(root) == (f"{at}/notes.txt",)


def test_a_split_hermes_model_goes_and_its_neighbours_stay(shelf, tmp_path, monkeypatch):
    root = tmp_path / "hermes_store"
    _write(root, {f"x-Q8_0-0000{i}-of-00002.gguf": _gguf() for i in (1, 2)})
    _write(
        root, {"x-Q4_K_M.gguf": _gguf(), "assets/mmproj-x.gguf": _gguf("clip"), "notes.txt": "mine"}
    )
    _scan_also(monkeypatch, hermes_dirs = (root,))
    _delete(root / "x-Q8_0-00001-of-00002.gguf")
    assert _left(root) == ("assets/mmproj-x.gguf", "notes.txt", "x-Q4_K_M.gguf")


@pytest.fixture
def media(monkeypatch):
    """The real Images and Video engines on the CPU, each with a model from my-models loaded by hand."""
    from core.inference import media_keepwarm, sd_cpp_backend, video
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO

    engines = {DIFFUSION: sd_cpp_backend.SdCppDiffusionBackend(), VIDEO: video.VideoBackend()}
    monkeypatch.setattr(
        media_keepwarm, "_ENGINES", {owner: lambda e = engine: e for owner, engine in engines.items()}
    )
    monkeypatch.setattr(actions, "_load_state_blocks_delete", REAL_GUARD)
    return engines[DIFFUSION], engines[VIDEO]


def _refused(path: Path) -> str:
    with pytest.raises(HTTPException) as caught:
        _delete(path)
    assert caught.value.status_code == 400 and path.exists()
    return caught.value.detail


def test_a_file_images_has_loaded_stays_until_it_is_unloaded(shelf, media):
    from core.inference.diffusion_families import detect_family
    from core.inference.sd_cpp_args import SdCppModelFiles
    from core.inference.sd_cpp_backend import _SdState

    images, _video = media
    names = ("z-image-Q4_K_M.gguf", "z-image-Q8_0.gguf", "Qwen3-4B-Q4_K_M.gguf")
    _write(
        shelf, {name: _gguf("qwen3" if name.startswith("Qwen") else "lumina2") for name in names}
    )
    loaded, spare, encoder = (shelf / name for name in names)
    images._state = _SdState(
        repo_id = str(shelf),
        base_repo = "Tongyi-MAI/Z-Image-Turbo",
        family = detect_family("unsloth/Z-Image-Turbo-GGUF"),
        device = "cpu",
        files = SdCppModelFiles(diffusion_model = str(loaded), llm = str(encoder)),
        gguf_filename = names[0],
    )
    for path in (loaded, encoder):
        assert _refused(path) == "Unload the model before deleting"
    _delete(spare)
    images._state = None
    _delete(loaded)
    _delete(encoder)
    assert _left(shelf) == ()


def test_both_files_of_a_loaded_video_model_stay_until_it_is_unloaded(shelf, media):
    from core.inference import video
    from core.inference.video_families import detect_video_family

    _images, videos = media
    names = [
        f"Wan2.2-T2V-A14B-{noise}-{quant}.gguf"
        for quant in ("Q4_K_M", "Q8_0")
        for noise in ("HighNoise", "LowNoise")
    ]
    _write(shelf, {name: _gguf("wan") for name in names})
    family = detect_video_family("Wan-AI/Wan2.2-T2V-A14B-Diffusers")
    videos._state = video._VideoLoadState(
        pipe = object(),
        family = family,
        repo_id = str(shelf),
        base_repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        device = "cpu",
        dtype = "float32",
        kind = "gguf",
        gguf_filename = names[0],
    )
    for name in names[:2]:
        assert _refused(shelf / name) == "Unload the model before deleting"
    _delete(shelf / names[2])
    videos._state = None
    _delete(shelf / names[1])
    assert _left(shelf) == (names[0], names[3])


def test_a_picked_text_encoder_or_vae_waits_for_the_diffusers_engine(shelf, media, monkeypatch):
    from types import SimpleNamespace

    from core.inference import diffusion, media_keepwarm
    from core.inference.diffusion_comfy_components import ComponentFileRef, ComponentOverrides
    from core.inference.gpu_arbiter import DIFFUSION

    engine = diffusion.DiffusionBackend()
    monkeypatch.setitem(media_keepwarm._ENGINES, DIFFUSION, lambda: engine)
    picked = shelf / "models" / "diffusion_models" / "z_image_turbo.safetensors"
    _write(shelf, {"models/diffusion_models/z_image_turbo.safetensors": DIT})
    (shelf / "models" / "vae").mkdir()
    files = diffusion._local_component_files(
        ComponentOverrides(
            files = {
                "text_encoder": ComponentFileRef(spec = "x", local_path = str(picked)),
                "vae": ComponentFileRef(spec = "a/b/c.safetensors", repo_id = "a/b"),
            }
        )
    )
    assert files == (str(picked),)
    engine._loading = diffusion._LoadingState(repo_id = "a/b", base_repo = "a/b", local_files = files)
    assert "An Images model load" in _refused(picked)
    engine._loading = None
    monkeypatch.setattr(engine, "status", lambda: {"loaded": True, "repo_id": "a/b"})
    engine._state = SimpleNamespace(local_files = files)
    assert _refused(picked) == "Unload the model before deleting"
    engine._state = None
    _delete(picked)
    assert not picked.exists()


def test_a_file_waits_for_a_load_from_its_folder(shelf, media, monkeypatch):
    images, videos = media
    _write(shelf, {"a-Q4_K_M.gguf": _gguf("flux")})
    for engine, words in ((images, "An Images model load"), (videos, "A Video model load")):
        monkeypatch.setattr(engine, "loading_repo_ids", lambda: (str(shelf),))
        assert words in _refused(shelf / "a-Q4_K_M.gguf")
        monkeypatch.setattr(engine, "loading_repo_ids", tuple)
    _delete(shelf / "a-Q4_K_M.gguf")
    assert _left(shelf) == ()


@pytest.mark.parametrize(
    "row, gone",
    [
        ("flux-2-klein-4b-Q4_K_M.gguf", ("flux-2-klein-4b-Q4_K_M.gguf",)),
        ("Wan2.2-TI2V-5B-Q4_K_M.gguf", ("Wan2.2-TI2V-5B-Q4_K_M.gguf",)),
        (
            "Wan2.2-TI2V-5B-Q8_0-00001-of-00002.gguf",
            tuple(f"Wan2.2-TI2V-5B-Q8_0-0000{i}-of-00002.gguf" for i in (1, 2)),
        ),
    ],
)
def test_each_model_listed_from_one_gguf_folder_is_deleted_alone(shelf, row, gone):
    folder = shelf / "unet" / "GGUF"
    _write(
        folder,
        {
            "flux-2-klein-4b-Q4_K_M.gguf": _gguf("flux"),
            "Wan2.2-TI2V-5B-Q4_K_M.gguf": _gguf("wan"),
            **{f"Wan2.2-TI2V-5B-Q8_0-0000{i}-of-00002.gguf": _gguf("wan") for i in (1, 2)},
            "notes.txt": "mine",
        },
    )
    before = set(_left(folder))
    [listed] = _rows(folder / row)
    assert _plan(listed.path, listed.inventory_id).file_count == len(gone)
    _delete(listed.path, listed.inventory_id)
    assert set(_left(folder)) == before - set(gone)


def test_a_file_that_arrives_after_the_question_stays_and_is_named(shelf):
    _write(shelf / "m", CHAT)
    row = _rows(shelf / "m")[0]
    asked = _plan(row.path, row.inventory_id)
    assert (asked.file_count, asked.kept_count, asked.refusal) == (len(CHAT), 0, None)
    _write(shelf / "m", {"notes.txt": "mine"})
    answer = _delete(row.path, row.inventory_id)
    assert (answer["kept"], answer["kept_count"]) == (["notes.txt"], 1)
    assert _left(shelf / "m") == ("notes.txt",)


def test_a_checkpoint_that_arrives_after_the_question_stops_the_delete(shelf):
    _write(shelf / "m", CHAT)
    row = _rows(shelf / "m")[0]
    assert _plan(row.path, row.inventory_id).refusal is None
    _write(shelf / "m", {"other_model.safetensors": ST})
    with pytest.raises(HTTPException) as caught:
        _delete(row.path, row.inventory_id)
    assert caught.value.status_code == 409 and "other_model.safetensors" in caught.value.detail
    assert len(_left(shelf / "m")) == len(CHAT) + 1


def test_the_question_asks_nothing_about_files_that_stay(shelf, monkeypatch):
    from hub.services.models import local_model_files as files

    _write(shelf / "m", {**CHAT, **{f"my_data/{i}.png": "x" for i in range(50)}})
    asked, real = [], os.lstat
    monkeypatch.setattr(
        files.os, "lstat", lambda path, **kw: asked.append(str(path)) or real(path, **kw)
    )
    assert len(files.plan_delete(shelf / "m", {"safetensors"}).kept) == 50
    assert not [path for path in asked if "my_data" in path and path.endswith(".png")]
