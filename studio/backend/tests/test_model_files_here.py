# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hub.services.models import cache_inventory
from hub.utils.model_files_here import ModelFilesHere

SETTINGS = {"model_index.json": 1, "transformer/config.json": 1, "vae/config.json": 1}
QWEN, QWEN_FP8 = "unsloth/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1-FP8"
QWEN_INT8 = "Qwen-Image-2.1-INT8-ConvRot.safetensors"
QWEN_ENCODER = "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"
QWEN_VAE = "vae/qwen_image_2.1_vae_bf16.safetensors"
QWEN_HOSTED = {QWEN_INT8: 7000, QWEN_ENCODER: 9000, QWEN_VAE: 300}
ZIMAGE, ZIMAGE_GGUF = "unsloth/Z-Image-Turbo", "unsloth/Z-Image-Turbo-GGUF"
ZIMAGE_PARTS = {
    "model_index.json": 1,
    "text_encoder/config.json": 1,
    "text_encoder/model-00001-of-00002.safetensors": 5000,
    "text_encoder/model-00002-of-00002.safetensors": 3000,
    "vae/diffusion_pytorch_model.safetensors": 200,
}


def repository(
    repo: str,
    files: dict[str, int],
    root: Path = Path("/cache"),
):
    folder = root / f"models--{repo.replace('/', '--')}"
    snap = folder / "snapshots" / "rev"
    listed = [
        SimpleNamespace(
            file_name = Path(name).name,
            file_path = snap / name,
            blob_path = str(folder / "blobs" / name.replace("/", "_")),
            size_on_disk = size,
        )
        for name, size in files.items()
    ]
    revision = SimpleNamespace(files = listed, snapshot_path = snap, commit_hash = "rev")
    return SimpleNamespace(repo_id = repo, repo_type = "model", repo_path = folder, revisions = [revision])


def total(
    repos: dict[str, dict[str, int]],
    repo: str,
    *,
    gguf: bool = False,
    listed_as: str = "",
) -> int:
    found = {name: repository(name, files) for name, files in repos.items()}
    here = ModelFilesHere([SimpleNamespace(repos = list(found.values()))])
    return sum(here.sizes(listed_as or repo, found[repo], gguf = gguf))


@pytest.fixture(autouse = True)
def no_hub(monkeypatch):
    from huggingface_hub import HfApi
    for call in ("model_info", "list_repo_files", "get_paths_info", "file_exists"):
        monkeypatch.setattr(HfApi, call, lambda *_a, **_k: pytest.fail("asked the Hub"))


def test_the_weights_encoder_and_vae_of_the_fp8_repository_count():
    assert total({QWEN: SETTINGS, QWEN_FP8: QWEN_HOSTED}, QWEN) == 16_303


def test_a_half_loaded_model_counts_what_is_here():
    assert total({QWEN: SETTINGS, QWEN_FP8: {QWEN_ENCODER: 9000}}, QWEN) == 9003
    assert total({QWEN: SETTINGS}, QWEN) == 0


def test_only_the_files_the_model_reads_count():
    hosted = {**QWEN_HOSTED, "Qwen-Image-2.1-FP8.safetensors": 7100, "README.md": 50}
    assert total({QWEN: SETTINGS, QWEN_FP8: hosted}, QWEN) == 16_303
    own = {
        **SETTINGS,
        "text_encoder/model.safetensors": 17_000,
        "vae/diffusion_pytorch_model.safetensors": 600,
    }
    assert total({QWEN: own, QWEN_FP8: QWEN_HOSTED}, QWEN) == 3 + 17_600 + 7000


def test_both_experts_of_a_video_model_count():
    wan, fp8 = "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "unsloth/Wan2.2-T2V-A14B-FP8"
    experts = {"Wan2.2-T2V-A14B-INT8.pt": 14_000, "Wan2.2-T2V-A14B-INT8-2.pt": 14_500}
    own = {**SETTINGS, "vae/diffusion_pytorch_model.safetensors": 500}
    encoder = {"Wan2.2-TI2V-5B-text_encoder-FP8.safetensors": 7000}
    repos = {wan: own, fp8: experts, "unsloth/Wan2.2-TI2V-5B-FP8": encoder}
    assert total(repos, wan) == 503 + 28_500 + 7000


def test_a_gguf_counts_the_encoder_and_vae_of_the_full_model_once():
    quants = {"z-image-turbo-Q4_K_M.gguf": 4000, "z-image-turbo-Q8_0.gguf": 7000}
    full = {**ZIMAGE_PARTS, "transformer/diffusion_pytorch_model.safetensors": 12_000}
    assert total({ZIMAGE_GGUF: quants, ZIMAGE: full}, ZIMAGE_GGUF, gguf = True) == 11_000 + 8201


def test_a_shared_encoder_counts_for_each_model_and_its_own_size_stays_what_delete_frees():
    base = "unsloth/Z-Image-GGUF"
    repos = {
        ZIMAGE_GGUF: {"z-image-turbo-Q4_K_M.gguf": 4000},
        base: {"z-image-Q4_K_M.gguf": 4100},
        ZIMAGE: ZIMAGE_PARTS,
    }
    assert total(repos, ZIMAGE_GGUF, gguf = True) == 4000 + 8201
    assert total(repos, base, gguf = True) == 4100 + 8201


def test_a_model_with_everything_in_one_repository_keeps_its_size():
    bnb = "unsloth/Z-Image-Turbo-unsloth-bnb-4bit"
    own = {**ZIMAGE_PARTS, "transformer/diffusion_pytorch_model.safetensors": 3500}
    repos = {bnb: own, "unsloth/Z-Image-Turbo-FP8": {"Z-Image-Turbo-INT8.safetensors": 6000}}
    assert total(repos, bnb) == 0
    assert total({"org/some-model": {"model.safetensors": 5}}, "org/some-model") == 0


def test_hidream_counts_its_llama_text_encoder():
    llama = {"config.json": 1, "model-00001-of-00002.safetensors": 9000}
    own = {**SETTINGS, "text_encoder/model.safetensors": 500}
    repos = {"unsloth/HiDream-I1-Dev": own, "unsloth/Meta-Llama-3.1-8B-Instruct": llama}
    assert total(repos, "unsloth/HiDream-I1-Dev") == 503 + 9001


def test_hidream_with_a_hosted_encoder_does_not_count_the_dense_llama_that_is_here_for_chat():
    fp8 = {"HiDream-I1-Full-text_encoder_4-INT8-ConvRot.safetensors": 5000}
    llama = {"config.json": 1, "model-00001-of-00002.safetensors": 9000}
    name = "unsloth/HiDream-I1-Full"
    repos = {
        name: SETTINGS,
        "unsloth/HiDream-I1-Full-FP8": fp8,
        "unsloth/Meta-Llama-3.1-8B-Instruct": llama,
    }
    assert total(repos, name) == 3 + 5000 + 1


def test_a_single_file_model_counts_the_dense_encoder_of_its_base():
    single, base = "Lightricks/LTX-2.3", "Lightricks/LTX-2"
    full = {
        "model_index.json": 1,
        "text_encoder/model.safetensors": 27_000,
        "vae/diffusion_pytorch_model.safetensors": 900,
        "transformer/diffusion_pytorch_model.safetensors": 40_000,
    }
    repos = {single: {"ltx-2.3-22b-distilled.safetensors": 46_000}, base: full}
    assert total(repos, single) == 46_000 + 27_000
    repos = {"org/LTX-2.3-LoRA": {"ltx-2.3-style-lora.safetensors": 300}, base: full}
    assert total(repos, "org/LTX-2.3-LoRA") == 0
    sdxl = "stabilityai/stable-diffusion-xl-base-1.0"
    repos = {"org/my-sdxl": {"my-sdxl.safetensors": 6900}, sdxl: {**full}}
    assert total(repos, "org/my-sdxl") == 0


def versions(repo: str, *files: dict[str, int], main: int):
    found = repository(repo, {})
    found.revisions = []
    for i, listed in enumerate(files):
        (revision,) = repository(repo, listed).revisions
        revision.commit_hash = f"rev{i}"
        revision.snapshot_path = revision.snapshot_path.parent / f"rev{i}"
        for file, name in zip(revision.files, listed):
            file.file_path = revision.snapshot_path / name
            file.blob_path += f"@{i}"
        revision.refs = frozenset({"main"} if i == main else ())
        found.revisions.append(revision)
    return found


def fields(
    repo,
    *others,
    row_size: int,
    gguf: bool = False,
    snapshot = None,
):
    here = ModelFilesHere([SimpleNamespace(repos = [repo, *others])])
    found = cache_inventory._total_size_fields(
        here,
        repo.repo_id,
        repo,
        row_size,
        task = "text-to-image",
        gguf = gguf,
        snapshot = snapshot,
    )
    return found.get("total_size_bytes"), found.get("elsewhere_size_bytes")


@pytest.mark.parametrize("main", [0, 1])
def test_older_versions_do_not_count(main):
    old = {**ZIMAGE_PARTS, "transformer/diffusion_pytorch_model.safetensors": 12_000}
    new = {**ZIMAGE_PARTS, "transformer/diffusion_pytorch_model-00001-of-00001.safetensors": 6000}
    own = versions(ZIMAGE, old, new, main = main)
    used = 12_000 if main == 0 else 6000
    assert fields(own, row_size = 2 * 8200 + 18_000) == (8202 + used, 0)
    quant = repository(ZIMAGE_GGUF, {"z-image-turbo-Q4_K_M.gguf": 4000})
    assert fields(quant, own, row_size = 4000, gguf = True) == (4000 + 8201, 8201)


def test_only_the_snapshot_that_the_row_loads_counts():
    old = {**SETTINGS, "vae/old.safetensors": 5000}
    model = versions(QWEN, old, SETTINGS, main = 1)
    hosted = versions(QWEN_FP8, {**QWEN_HOSTED, QWEN_INT8: 6000}, QWEN_HOSTED, main = 1)
    for row_size in (5006, 90_000):
        assert fields(model, hosted, row_size = row_size) == (16_303, 16_300)
    loaded = model.revisions[0].snapshot_path
    assert fields(model, hosted, row_size = 1, snapshot = loaded) == (5003 + 16_000, 16_000)


def test_a_quantization_of_an_older_revision_counts_once():
    q4, q8 = "z-image-turbo-Q4_K_M.gguf", "z-image-turbo-Q8_0.gguf"
    base = repository(ZIMAGE, ZIMAGE_PARTS)
    model = versions(ZIMAGE_GGUF, {q4: 3900, "README.md": 9}, {q4: 4000, q8: 7000}, main = 1)
    assert fields(model, base, row_size = 14_900, gguf = True) == (11_000 + 8201, 8201)
    model = versions(ZIMAGE_GGUF, {q4: 3900}, {q8: 7000}, main = 1)
    assert fields(model, base, row_size = 10_900, gguf = True) == (10_900 + 8201, 8201)


def test_an_audio_model_leaves_out_its_older_version(tmp_path):
    codec = repository("org/codec", {"model.safetensors": 800})
    own = versions("org/tts", {"model.safetensors": 3900}, {"model.safetensors": 4000}, main = 1)
    (tmp_path / "audio_tokenizer_config.json").write_text(
        '{"audio_tokenizer_name_or_path": "org/codec"}'
    )
    here = ModelFilesHere([SimpleNamespace(repos = [codec, own])])
    found = cache_inventory._total_size_fields(
        here,
        "org/tts",
        own,
        7900,
        task = None,
        gguf = False,
        audio_type = "higgs_tts2",
        snapshot = tmp_path,
    )
    assert found == {"total_size_bytes": 4800, "elsewhere_size_bytes": 800}


def test_files_that_came_with_different_versions_all_count():
    hosted = versions(
        QWEN_FP8, {QWEN_INT8: 7000}, {QWEN_ENCODER: 9000}, {QWEN_VAE: 300, QWEN_INT8: 7001}, main = 2
    )
    own = repository(QWEN, SETTINGS)
    here = ModelFilesHere([SimpleNamespace(repos = [own, hosted])])
    assert here.sizes(QWEN, own, gguf = False) == (3, 16_301)


def test_an_audio_model_counts_the_codec_it_names(tmp_path):
    (tmp_path / "audio_tokenizer_config.json").write_text(
        json.dumps({"audio_tokenizer_name_or_path": "org/codec"})
    )
    codec = repository("org/codec", {"config.json": 1, "model.safetensors": 800})
    here = ModelFilesHere([SimpleNamespace(repos = [codec])])
    assert here.audio_bytes("higgs_tts2", tmp_path) == 801
    assert here.audio_bytes("minimax_music3", tmp_path) == 0


@pytest.mark.parametrize(
    "task, size", [("text-to-image", 16_303), ("text-generation", None), (None, None)]
)
def test_only_media_rows_carry_a_total(task, size):
    repos = [repository(QWEN, SETTINGS), repository(QWEN_FP8, QWEN_HOSTED)]
    here = ModelFilesHere([SimpleNamespace(repos = repos)])
    fields = cache_inventory._total_size_fields(here, QWEN, repos[0], 3, task = task, gguf = False)
    assert fields.get("total_size_bytes") == size


def test_a_total_that_cannot_be_read_keeps_the_own_size(monkeypatch):
    monkeypatch.setattr(ModelFilesHere, "elsewhere", lambda *_a, **_k: 1 / 0)
    assert total({QWEN: SETTINGS, QWEN_FP8: QWEN_HOSTED}, QWEN) == 0


@pytest.mark.parametrize("hosted", [False, True])
def test_the_download_of_hidream_names_its_llama_text_encoder(hosted):
    from core.inference.diffusion_hidream import HIDREAM_LLAMA_REPO, hidream_te4_plan_files

    names = {
        "config.json": 1,
        "tokenizer.json": 20,
        "model-00001-of-00001.safetensors": 9000,
        "README.md": 5,
        "original/params.json": 7,
    }
    siblings = [SimpleNamespace(rfilename = n, size = s) for n, s in names.items()]

    class Api:
        def model_info(self, repo, **_kwargs):
            assert repo == HIDREAM_LLAMA_REPO
            return SimpleNamespace(sha = "abc", siblings = siblings)

    revision, files = hidream_te4_plan_files(Api(), dense = not hosted)
    assert revision == "abc"
    assert sum(files.values()) == (21 if hosted else 9021)


def test_a_model_with_only_its_vae_here_is_no_second_entry(monkeypatch, tmp_path):
    from hub.services.models import local_inventory

    snap = tmp_path / "models--unsloth--Krea-2-Turbo" / "snapshots" / "rev"
    (snap / "vae").mkdir(parents = True)
    (snap / "transformer").mkdir()
    (snap.parent.parent / "refs").mkdir()
    (snap.parent.parent / "refs" / "main").write_text("rev")
    (snap / "model_index.json").write_text(
        '{"_class_name": "Krea2Pipeline", "transformer": ["diffusers", "Krea2Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLQwenImage"]}'
    )
    for name in ("transformer/config.json", "vae/config.json"):
        (snap / name).write_text("{}")
    (snap / "vae/diffusion_pytorch_model.safetensors").write_bytes(bytes(500))
    for complete in (True, False):
        monkeypatch.setattr(local_inventory, "_prequant_stands_in", lambda *_a, c = complete: c)
        (row,) = local_inventory._scan_hf_cache(tmp_path)
        assert (row.partial, row.model_format) == (
            (False, "safetensors") if complete else (True, "unknown")
        )
        (row,) = local_inventory._scan_hf_cache(tmp_path, active_cache = False)
        assert row.partial and row.model_format == "unknown"


LTX_PARTS = (
    "text_embedding_projection.video_aggregate_embed.weight",
    "vae.decoder.conv_in.conv.weight",
    "audio_vae.decoder.conv_in.conv.weight",
    "vocoder.vocoder.conv_pre.weight",
)


@pytest.mark.parametrize(
    "held, extra", [(LTX_PARTS, 0), ((), 111), (LTX_PARTS[1:], 100), (None, 111)]
)
def test_an_ltx23_file_counts_only_the_parts_it_lacks(tmp_path, monkeypatch, held, extra):
    from core.inference import diffusion_component_sizes as sizes

    single, base, more = "Lightricks/LTX-2.3", "Lightricks/LTX-2", "unsloth/LTX-2.3-GGUF"
    name, start = "ltx-2.3-22b-distilled.safetensors", "ltx-2.3-22b-distilled"
    model = repository(single, {name: 46_000}, tmp_path)
    path = model.revisions[0].files[0].file_path
    path.parent.mkdir(parents = True)
    row = {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
    header = json.dumps({n: row for n in ("model.diffusion_model.x", *(held or ()))}).encode()
    path.write_bytes(b"" if held is None else len(header).to_bytes(8, "little") + header + b"00")
    parts = {
        f"text_encoders/{start}_embeddings_connectors.safetensors": 100,
        f"vae/{start}_video_vae.safetensors": 10,
        f"vae/{start}_audio_vae.safetensors": 1,
    }
    repos = [model, repository(base, {"text_encoder/m.safetensors": 27_000})]

    def size(*others):
        return sum(
            ModelFilesHere([SimpleNamespace(repos = [*repos, *others])]).sizes(
                single, model, gguf = False
            )
        )

    reads, read = [], sizes.read_safetensors_header
    monkeypatch.setattr(sizes, "read_safetensors_header", lambda p: reads.append(p) or read(p))
    assert size() == 73_000 and not reads
    dev = {n.replace("distilled", "dev"): 5 for n in parts}
    assert size(repository(more, {**parts, **dev})) == 73_000 + extra
    size(repository(more, parts))
    assert len(reads) == (2 if held is None else 1)


def test_an_ltx23_file_is_read_from_the_snapshot_that_is_sized(tmp_path, monkeypatch):
    from hub.utils import model_files_here as here

    repo, name = "Lightricks/LTX-2.3", "ltx-2.3-22b-distilled.safetensors"
    part = "vae/ltx-2.3-22b-distilled_video_vae.safetensors"
    full, bare = (repository(repo, {name: 46_000}, tmp_path / n) for n in ("full", "bare"))
    monkeypatch.setattr(
        here, "_ltx23_parts_lacking", lambda path, *_a: () if "full" in path else (part,)
    )
    repos = [full, bare, repository("unsloth/LTX-2.3-GGUF", {part: 10}, tmp_path)]
    files = ModelFilesHere([SimpleNamespace(repos = repos)])
    assert [sum(files.sizes(repo, r, gguf = False)) for r in (full, bare)] == [0, 46_010]


def test_the_ltx23_fp8_repository_needs_no_separate_parts():
    repo, name = "unsloth/LTX-2.3-FP8", "vae/ltx-2.3-22b-distilled_video_vae.safetensors"
    files = {"ltx-2.3-22b-distilled.safetensors": 46_000, "LTX-2.3-FP8.safetensors": 19_000}
    assert total({repo: files, "unsloth/LTX-2.3-GGUF": {name: 1_450}}, repo) == 0


def one_file(tmp_path, repos: dict[str, dict[str, int]], repo: str):
    found = {name: repository(name, files, tmp_path) for name, files in repos.items()}
    here = ModelFilesHere([SimpleNamespace(repos = list(found.values()))])
    return here.one_file_model(repo, found[repo])


LTX2_SETTINGS = dict.fromkeys(
    (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "text_encoder/config.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
    ),
    0,
)
LTX25_PARTS = {
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors": 26_000,
    "vae/ltx-2.5-video-vae-conv-bf16.safetensors": 1_400,
    "vae/ltx-2.5-audio-vae-bf16.safetensors": 300,
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors": 900,
}


def test_a_copy_of_the_ltx25_file_in_another_cache_is_not_counted(tmp_path):
    repo = "Lightricks/LTX-2.5"
    dit = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
    copies = [repository(repo, {dit: 42_000}, tmp_path / n) for n in ("a", "b")]
    for n, copy in zip("ab", copies):
        blob = copy.revisions[0].files[0]
        blob.blob_path = tmp_path / f"{n}.bin"
        blob.blob_path.write_bytes(b"x")
    parts = repository("unsloth/LTX-2.5-GGUF", LTX25_PARTS, tmp_path)
    here = ModelFilesHere([SimpleNamespace(repos = [*copies, parts])])
    assert [here.one_file_model(repo, copy) for copy in copies] == [(42_000, 28_600, ())] * 2


def test_a_one_file_repository_has_the_size_of_all_it_loads(tmp_path, monkeypatch):
    from hub.utils import model_files_here

    monkeypatch.setattr(model_files_here, "_ltx23_parts_lacking", lambda *_a: ())
    full, fp8 = "ltx-2.3-22b-distilled.safetensors", "LTX-2.3-FP8.safetensors"
    weight = {"LTX-2-text_encoder-FP8.safetensors": 15_000}
    encoder = {"unsloth/LTX-2-FP8": {**weight, **LTX2_SETTINGS}}
    for left_out in LTX2_SETTINGS:
        some = {name: 0 for name in LTX2_SETTINGS if name != left_out}
        found = {"Lightricks/LTX-2.3": {full: 46_000}, "unsloth/LTX-2-FP8": {**weight, **some}}
        size = (46_000, 15_000, ("text_encoder",))
        assert one_file(tmp_path, found, "Lightricks/LTX-2.3") == size
    for repo in ("Lightricks/LTX-2.3", "unsloth/LTX-2.3-FP8"):
        assert one_file(tmp_path, {repo: {full: 46_000}, **encoder}, repo) == (46_000, 15_000, ())
        assert one_file(tmp_path, {repo: {full: 46_000}}, repo) == (0, 0, ("text_encoder",))
    shards = {f"text_encoder/m-0000{n}-of-00002.safetensors": 13_000 for n in (1, 2)}
    for here, missing in ((shards, ()), (dict([*shards.items()][:1]), ("text_encoder",))):
        found = {
            "Lightricks/LTX-2.3": {full: 46_000},
            "Lightricks/LTX-2": {**here, **LTX2_SETTINGS},
        }
        size = (46_000, sum(here.values()), missing)
        assert one_file(tmp_path, found, "Lightricks/LTX-2.3") == size
    hosted = "unsloth/LTX-2.3-FP8"
    both = {hosted: {full: 46_000, fp8: 19_000}, **encoder}
    assert one_file(tmp_path, both, hosted) == (65_000, 15_000, ())
    assert one_file(tmp_path, {hosted: {fp8: 19_000}, **encoder}, hosted) == (0, 0, None)
    dev = {hosted: {"ltx-2.3-22b-dev.safetensors": 46_000}, **encoder}
    assert one_file(tmp_path, dev, hosted) == (46_000, 15_000, None)

    repo, dit = "Lightricks/LTX-2.5", "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16"
    model = {f"{dit}.safetensors": 42_000}
    base = {"Lightricks/LTX-2.5-Diffusers": {"text_encoder/model.safetensors": 24_000}}
    parts = {"unsloth/LTX-2.5-GGUF": LTX25_PARTS}
    assert one_file(tmp_path, {repo: model, **parts, **base}, repo) == (42_000, 28_600, ())
    assert one_file(tmp_path, {repo: model, **base}, repo) == (0, 0, ("text_encoder", "vae"))
    assert one_file(tmp_path, {repo: {**model, **LTX25_PARTS}}, repo) == (0, 0, ())
    lower = repo.lower()
    assert one_file(tmp_path, {lower: {**model, **LTX25_PARTS}}, lower) == (0, 0, ())
    dev = {"diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors": 42_000}
    assert one_file(tmp_path, {repo: {**dev, **LTX25_PARTS}}, repo)[2] is None
    for left_out in LTX25_PARTS:
        some = {name: size for name, size in LTX25_PARTS.items() if name != left_out}
        found = one_file(tmp_path, {repo: model, "unsloth/LTX-2.5-GGUF": some}, repo)
        part = "text_encoder" if left_out.startswith("text_encoders") else "vae"
        assert found == (42_000, 28_600 - LTX25_PARTS[left_out], (part,))


@pytest.mark.parametrize(
    "repo, files",
    [
        ("unsloth/Qwen-Image-2.1-FP8", {"Qwen-Image-2.1-FP8.safetensors": 7_000}),
        ("unsloth/Qwen-Image-ComfyUI", {"split_files/vae/qwen_image_vae.safetensors": 250}),
        ("org/LTX-2.3-LoRA", {"ltx-2.3-style-lora.safetensors": 300}),
        ("org/some-model", {"some-model.safetensors": 5_000}),
    ],
)
def test_parts_and_unknown_files_are_no_one_file_model(tmp_path, repo, files):
    shared = {
        "unsloth/Qwen-Image-2.1": {"text_encoder/model.safetensors": 9_000},
        "unsloth/LTX-2-FP8": {"LTX-2-text_encoder-FP8.safetensors": 15_000},
    }
    assert one_file(tmp_path, {repo: files, **shared}, repo) == (0, 0, None)


def hub_folder(hub: Path, repo: str, files: dict[str, int]) -> Path:
    folder = hub / f"models--{repo.replace('/', '--')}"
    (folder / "refs").mkdir(parents = True)
    (folder / "refs/main").write_text("rev")
    (folder / "blobs").mkdir()
    for name, size in files.items():
        path = folder / "snapshots/rev" / name
        path.parent.mkdir(parents = True, exist_ok = True)
        blob = folder / "blobs" / name.replace("/", "_")
        blob.write_bytes(bytes(size))
        path.symlink_to(blob)
    return folder


@pytest.mark.parametrize("linked", [False, True])
def test_the_list_gives_a_one_file_repository_its_full_size(tmp_path, monkeypatch, linked):
    import asyncio

    from hub.services.models import local_inventory
    from hub.utils import inventory_scan, model_files_here
    from huggingface_hub import scan_cache_dir

    monkeypatch.setattr(model_files_here, "_ltx23_parts_lacking", lambda *_a: ())
    hub, own = tmp_path / "hub", tmp_path / "own"
    name = "ltx-2.3-22b-distilled.safetensors"
    if linked:
        (tmp_path / "disk").mkdir()
        hub.symlink_to(tmp_path / "disk", target_is_directory = True)
    folder = hub_folder(hub, "Lightricks/LTX-2.3", {name: 460})
    hub_folder(
        hub, "unsloth/LTX-2-FP8", {"LTX-2-text_encoder-FP8.safetensors": 150, **LTX2_SETTINGS}
    )
    (own / "LTX-2.3").mkdir(parents = True)
    (own / "LTX-2.3" / name).write_bytes(bytes(460))
    monkeypatch.setattr(inventory_scan, "all_hf_cache_scans", lambda: [scan_cache_dir(hub)])

    def listed():
        rows = [*local_inventory._scan_hf_cache(hub), *local_inventory._scan_models_dir(own)]
        response = local_inventory.LocalModelListResponse(models_dir = str(own), models = rows)

        async def scanned(*_args, **_kwargs):
            return response

        monkeypatch.setattr(local_inventory, "_scan_local_models_response", scanned)
        inventory_scan.invalidate_hf_cache_scans()
        models = asyncio.run(local_inventory.list_local_models_response()).models
        return {
            (row.source, row.model_id): (
                row.size_bytes,
                row.total_size_bytes,
                row.elsewhere_size_bytes,
                row.one_file_ready,
            )
            for row in models
        }

    rows = listed()
    assert rows["hf_cache", "Lightricks/LTX-2.3"] == (460, 610, 150, True)
    assert [key[1] for key, row in rows.items() if row[1] or row[3]] == ["Lightricks/LTX-2.3"]
    assert [row for key, row in rows.items() if key[0] != "hf_cache"] == [(460, None, None, False)]
    (folder / "blobs/other.incomplete").write_bytes(bytes(10))
    assert listed()["hf_cache", "Lightricks/LTX-2.3"][3] is False


def test_a_one_file_model_names_what_is_missing(tmp_path, monkeypatch):
    from hub.services.models import local_inventory
    from hub.utils import inventory_scan
    from huggingface_hub import scan_cache_dir

    hub_folder(tmp_path, "unsloth/LTX-2.3-FP8", {"ltx-2.3-22b-distilled.safetensors": 460})
    hub_folder(
        tmp_path,
        "Lightricks/LTX-2.5",
        {"diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors": 420},
    )
    monkeypatch.setattr(inventory_scan, "all_hf_cache_scans", lambda: [scan_cache_dir(tmp_path)])
    rows = local_inventory._scan_hf_cache(tmp_path)
    for row in rows:
        row.task = "text-to-video"
    rows = local_inventory._parts_with_their_model(local_inventory._with_one_file_sizes(rows))
    missing = {row.model_id: row.missing_parts for row in rows}
    assert missing["Lightricks/LTX-2.5"] == ["text_encoder", "vae"]
    assert "text_encoder" in missing["unsloth/LTX-2.3-FP8"]


LTX25_HOME = "unsloth/LTX-2.5-GGUF"
LTX25_WHOLE = {
    "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors": 420,
    **{name: size // 100 for name, size in LTX25_PARTS.items()},
}
LTX23_FILE = {"ltx-2.3-22b-distilled.safetensors": 460}
LTX2_ENCODER = {"LTX-2-text_encoder-FP8.safetensors": 150, **LTX2_SETTINGS}


def hub_rows(hub: Path, monkeypatch) -> list:
    import asyncio

    from hub.services.models import local_inventory
    from hub.utils import inventory_scan, model_files_here
    from huggingface_hub import scan_cache_dir

    monkeypatch.setattr(model_files_here, "_ltx23_parts_lacking", lambda *_a: ())
    monkeypatch.setattr(inventory_scan, "all_hf_cache_scans", lambda: [scan_cache_dir(hub)])
    response = local_inventory.LocalModelListResponse(
        models_dir = str(hub), models = local_inventory._scan_hf_cache(hub)
    )

    async def scanned(*_args, **_kwargs):
        return response

    monkeypatch.setattr(local_inventory, "_scan_local_models_response", scanned)
    inventory_scan.invalidate_hf_cache_scans()
    return asyncio.run(local_inventory.list_local_models_response()).models


def shown(rows: list) -> dict:
    return {
        row.model_id: (
            row.total_size_bytes or row.size_bytes,
            row.one_file_ready,
            row.missing_parts,
        )
        for row in rows
    }


def test_ltx25_that_studio_fetched_is_listed_as_the_model(tmp_path, monkeypatch):
    folder = hub_folder(tmp_path, LTX25_HOME, LTX25_WHOLE)
    (row,) = hub_rows(tmp_path, monkeypatch)
    model = "Lightricks/LTX-2.5"
    assert (row.model_id, row.load_id or row.id, row.display_name) == (model, model, "LTX-2.5")
    assert (row.size_bytes, row.one_file_ready, row.missing_parts) == (706, True, [])
    assert Path(row.path) == folder


@pytest.mark.parametrize("left_out", LTX25_WHOLE)
def test_ltx25_with_a_part_missing_names_the_part(tmp_path, monkeypatch, left_out):
    folder = hub_folder(
        tmp_path, LTX25_HOME, {name: size for name, size in LTX25_WHOLE.items() if name != left_out}
    )
    kind = {"diffusion_models": "model", "text_encoders": "text_encoder"}
    part = kind.get(left_out.partition("/")[0], "vae")
    (row,) = hub_rows(tmp_path, monkeypatch)
    assert (row.model_id, row.one_file_ready, row.missing_parts) == (
        "Lightricks/LTX-2.5",
        False,
        [part],
    )
    (folder / "blobs/other.incomplete").write_bytes(bytes(10))
    (row,) = hub_rows(tmp_path, monkeypatch)
    assert (row.model_id, row.one_file_ready, row.partial) == ("Lightricks/LTX-2.5", False, True)


def test_a_quant_beside_ltx25_keeps_the_row_of_its_repository(tmp_path, monkeypatch):
    from hub.services.models import local_inventory

    quant = {"distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf": 130}
    hub_folder(tmp_path / "a", LTX25_HOME, {**LTX25_WHOLE, **quant})
    rows = hub_rows(tmp_path / "a", monkeypatch)
    assert [(row.model_id, row.model_format) for row in rows] == [(LTX25_HOME, "gguf")]
    monkeypatch.setattr(
        local_inventory, "_gguf_variant_state_summary", lambda *_a, **_k: (True, 130)
    )
    folder = hub_folder(tmp_path / "b", LTX25_HOME, LTX25_WHOLE)
    (folder / "blobs/quant.incomplete").write_bytes(bytes(10))
    rows = hub_rows(tmp_path / "b", monkeypatch)
    assert {row.model_id for row in rows} == {LTX25_HOME}
    assert not any(row.one_file_ready for row in rows)


def test_a_file_that_broke_off_beside_a_whole_model_keeps_the_repository_name(
    tmp_path, monkeypatch
):
    folder = hub_folder(tmp_path, LTX25_HOME, LTX25_WHOLE)
    (folder / "blobs/other.incomplete").write_bytes(bytes(10))
    (row,) = hub_rows(tmp_path, monkeypatch)
    assert (row.model_id, row.one_file_ready, row.partial) == (LTX25_HOME, False, True)


def test_two_copies_of_a_one_file_model_are_one_name(tmp_path, monkeypatch):
    hub_folder(tmp_path, "unsloth/LTX-2-FP8", LTX2_ENCODER)
    hub_folder(tmp_path, "unsloth/LTX-2.3-FP8", LTX23_FILE)
    listed = shown(hub_rows(tmp_path, monkeypatch))
    assert listed["Lightricks/LTX-2.3"] == (610, True, [])
    assert "unsloth/LTX-2.3-FP8" not in listed
    hub_folder(tmp_path, "Lightricks/LTX-2.3", LTX23_FILE)
    names = [row.model_id for row in hub_rows(tmp_path, monkeypatch) if row.one_file_ready]
    assert sorted(names) == ["Lightricks/LTX-2.3", "unsloth/LTX-2.3-FP8"]


def test_delete_finds_the_repository_that_keeps_the_model(tmp_path, monkeypatch):
    from hub.services.models import cache_inventory
    from huggingface_hub import scan_cache_dir

    folder = hub_folder(tmp_path, LTX25_HOME, LTX25_WHOLE)
    monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", lambda: [scan_cache_dir(tmp_path)])
    stored = cache_inventory.artifact_mirror_delete_id
    assert stored("Lightricks/LTX-2.5", str(folder)) == LTX25_HOME
    assert stored("Lightricks/LTX-2.5", None) == LTX25_HOME
    quant = folder / "snapshots/rev/ltx-2.5-22b-distilled-Q4_K_M.gguf"
    quant.write_bytes(bytes(10))
    assert stored("Lightricks/LTX-2.5", str(folder)) is None


def test_a_model_with_an_int8_pt_file_counts_every_weight_format(tmp_path):
    repo = "unsloth/Wan2.2-TI2V-5B-FP8"
    parts = {
        "model_index.json": 1,
        "Wan2.2-TI2V-5B-text_encoder-FP8.safetensors": 7_700,
        "vae/diffusion_pytorch_model.safetensors": 2_800,
    }
    int8 = repository(repo, {**parts, "Wan2.2-TI2V-5B-INT8.pt": 5_000}, tmp_path)
    here = ModelFilesHere([SimpleNamespace(repos = [int8])])
    assert here.sizes(repo, int8, gguf = False) == (15_501, 0)
    plain = repository(repo, parts, tmp_path)
    here = ModelFilesHere([SimpleNamespace(repos = [plain])])
    assert here.sizes(repo, plain, gguf = False) == (0, 0)


@pytest.mark.parametrize("left_out", ["shard", *LTX2_SETTINGS])
def test_ltx23_without_a_shard_or_a_setting_is_not_listed_as_ready(tmp_path, monkeypatch, left_out):
    shards = {f"text_encoder/m-0000{n}-of-00002.safetensors": 130 for n in (1, 2)}
    base = {**shards, **LTX2_SETTINGS}
    del base[left_out if left_out in base else "text_encoder/m-00002-of-00002.safetensors"]
    hub_folder(tmp_path, "unsloth/LTX-2.3-FP8", LTX23_FILE)
    hub_folder(tmp_path, "Lightricks/LTX-2", base)
    row = shown(hub_rows(tmp_path, monkeypatch))["Lightricks/LTX-2.3"]
    assert row[1:] == (False, ["text_encoder"])


def test_a_second_cache_does_not_add_to_ltx25_or_take_its_name(tmp_path, monkeypatch):
    from hub.services.models import local_inventory
    from hub.utils import inventory_scan
    from huggingface_hub import scan_cache_dir

    hubs = [tmp_path / "active", tmp_path / "other"]
    for hub in hubs:
        hub_folder(hub, LTX25_HOME, LTX25_WHOLE)
    scans = [scan_cache_dir(hub) for hub in hubs]
    monkeypatch.setattr(inventory_scan, "all_hf_cache_scans", lambda: scans)
    rows = [
        *local_inventory._scan_hf_cache(hubs[0], active_cache = True),
        *local_inventory._scan_hf_cache(hubs[1], active_cache = False),
    ]
    for row in rows:
        row.task = "text-to-video"
    rows = local_inventory._one_file_rows_by_their_model(local_inventory._with_one_file_sizes(rows))
    assert [(row.model_id, row.total_size_bytes, row.size_bytes) for row in rows] == [
        ("Lightricks/LTX-2.5", None, 706),
        (LTX25_HOME, None, 706),
    ]


def test_a_copy_in_an_inactive_cache_does_not_keep_the_name(tmp_path, monkeypatch):
    from hub.services.models import local_inventory
    from hub.utils import inventory_scan
    from huggingface_hub import scan_cache_dir

    hubs = [tmp_path / "active", tmp_path / "other"]
    hub_folder(hubs[0], LTX25_HOME, LTX25_WHOLE)
    hub_folder(hubs[1], "Lightricks/LTX-2.5", LTX25_WHOLE)
    scans = [scan_cache_dir(hub) for hub in hubs]
    monkeypatch.setattr(inventory_scan, "all_hf_cache_scans", lambda: scans)
    rows = [
        *local_inventory._scan_hf_cache(hubs[0], active_cache = True),
        *local_inventory._scan_hf_cache(hubs[1], active_cache = False),
    ]
    for row in rows:
        row.task = "text-to-video"
    rows = local_inventory._one_file_rows_by_their_model(local_inventory._with_one_file_sizes(rows))
    assert [(row.model_id, row.active_cache, row.one_file_ready) for row in rows] == [
        ("Lightricks/LTX-2.5", True, True),
        ("Lightricks/LTX-2.5", False, True),
    ]
    assert len({row.inventory_id for row in rows}) == 2
