# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import same_media_load, torch_free, video as v, video_sd_cpp as native
from core.inference.video_release_files import companion_folder, local_partner

HIGH = "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"
LOW = "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf"
WAN = (HIGH, LOW, HIGH.replace("Q4_K_M", "Q8_0"), "VAE/Wan2.1_VAE.safetensors")
LTX25 = (
    "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf",
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
)
LTX23 = (
    "distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf",
    "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
    "vae/ltx-2.3-22b-distilled_video_vae.safetensors",
    "vae/ltx-2.3-22b-distilled_audio_vae.safetensors",
)


def _put(root: Path, *names: str) -> Path:
    for name in names:
        (root / name).parent.mkdir(parents = True, exist_ok = True)
        (root / name).write_bytes(b"GGUF")
    return root


@pytest.fixture
def tmp_path(tmp_path):
    """macOS puts tmp_path under /private/var, which Studio refuses as a model folder."""
    from storage import studio_db

    if not studio_db.is_denied_system_path(os.path.realpath(tmp_path)):
        yield tmp_path
        return
    allowed = Path.home() / ".unsloth-studio-tests" / uuid.uuid4().hex
    allowed.mkdir(parents = True)
    try:
        yield allowed
    finally:
        shutil.rmtree(allowed, ignore_errors = True)


@pytest.fixture
def added():
    from storage import studio_db

    ids = []

    def add(folder: Path) -> Path:
        row, _ = studio_db.add_scan_folder_with_status(str(folder))
        ids.append(row["id"])
        return Path(row["path"])

    yield add
    for folder_id in ids:
        studio_db.remove_scan_folder(folder_id)


@pytest.fixture(params = [False, True], ids = ["pytorch", "native"])
def no_torch(request, monkeypatch):
    for module in (torch_free, v, native):
        monkeypatch.setattr(module, "torch_absent", lambda: request.param)
    monkeypatch.setattr(native, "host_device", lambda: "mps")
    monkeypatch.setattr(v, "_ensure_mp4_encoder_available", lambda: None)
    return request.param


def _picks(root: Path, name: str) -> tuple:
    path = root / name
    return ((str(path.parent), path.name), (str(path), path.name))


def _roles(pick, release) -> dict[str, str]:
    files = native.native_files(v._detect_load_family(release, pick[1], None), *pick)
    return {
        f.role: str(path if (path := Path(f.repo)).is_file() else path / f.filename)
        for f in files
        if Path(f.repo).exists()
    }


@pytest.mark.parametrize("name, partner", [(HIGH, LOW), (LOW, HIGH)])
def test_the_two_wan_files_load_as_a_pair(tmp_path, added, no_torch, name, partner):
    root = added(_put(tmp_path / "models" / "Wan2.2-T2V-A14B-GGUF", *WAN))
    for pick in _picks(root, name):
        fam = v.VideoBackend().validate_load_request(pick[0], gguf_filename = pick[1])
        assert fam.name == "wan2.2-t2v-a14b"
        found = v.VideoBackend._resolve_moe_partner_path(*pick, None)
        assert os.path.samefile(found, root / partner)
        assert _roles(pick, "") == {
            "high_noise_diffusion_model": str(root / HIGH),
            "diffusion_model": str(root / LOW),
        }


@pytest.mark.parametrize("files", [LTX25, LTX23], ids = ["ltx-2.5", "ltx-2.3"])
@pytest.mark.parametrize("above", [0, 1])
def test_ltx_takes_its_files_from_the_release_folder(tmp_path, added, monkeypatch, files, above):
    root = _put((tmp_path / "models" / "release").resolve(), *files)
    added(root.parents[above - 1] if above else root)
    asked = []
    monkeypatch.setattr(
        "huggingface_hub.HfApi",
        lambda **_: SimpleNamespace(
            model_info = lambda repo, **_k: (
                asked.append(repo)
                or SimpleNamespace(
                    sha = "c0ffee",
                    siblings = [SimpleNamespace(rfilename = f.filename, size = 5) for f in listed],
                )
            )
        ),
    )
    for pick in _picks(root, files[0]):
        fam = v._detect_load_family("", pick[1], None)
        listed = native.native_files(fam, *pick)
        assert set(_roles(pick, "").values()) == {str(root / f) for f in files}
        plan = native.download_plan(fam, *pick, hf_token = None)
        fetched = [name for entry in plan["entries"] for name in entry["files"]]
        assert fetched == ([] if files is LTX25 else [native._LTX23_TE.filename])
    assert set(asked) <= {native._LTX23_TE.repo}


@pytest.mark.parametrize("added_folder", [None, "HighNoise"])
def test_nothing_above_the_added_folder_is_read(tmp_path, added, no_torch, added_folder):
    root = _put(tmp_path.resolve() / "release", *WAN, *LTX25)
    if added_folder:
        added(root / added_folder)
        added(root / "distilled")
    for pick in _picks(root, HIGH):
        with pytest.raises(ValueError, match = "folder 'LowNoise' next to this one, add the folder"):
            v.VideoBackend().validate_load_request(pick[0], gguf_filename = pick[1])
        assert str(root / LOW) not in _roles(pick, "").values()
    for pick in _picks(root, LTX25[0]):
        assert set(_roles(pick, "").values()) == {str(root / LTX25[0])}


def test_a_missing_partner_is_named_where_it_belongs(tmp_path, added, no_torch):
    root = added(_put(tmp_path / "release", *WAN))
    lone = HIGH.replace("Q4_K_M", "Q8_0")
    for pick in _picks(root, lone):
        with pytest.raises(ValueError) as refusal:
            v.VideoBackend().validate_load_request(pick[0], gguf_filename = pick[1])
        assert f"'{LOW.replace('Q4_K_M', 'Q8_0')}' is not in {root}" in str(refusal.value)


def test_another_quants_half_is_never_taken(tmp_path, added, no_torch):
    root = _put(
        tmp_path / "release", "Q4_K_M/wan2.2_t2v_high_noise.gguf", "Q8_0/wan2.2_t2v_low_noise.gguf"
    )
    pick = (str(added(root) / "Q4_K_M"), "wan2.2_t2v_high_noise.gguf")
    with pytest.raises(ValueError, match = "'wan2.2_t2v_low_noise.gguf' is not in the same folder"):
        v.VideoBackend().validate_load_request(
            pick[0], gguf_filename = pick[1], family_override = "wan2.2-t2v-a14b"
        )


def test_the_picked_folder_comes_first(tmp_path, added):
    beside = [f"HighNoise/{Path(LOW).name}", *(f"distilled/{name}" for name in LTX25[1:])]
    root = added(_put(tmp_path / "release", *WAN, *LTX25, *beside))
    pick = _picks(root, HIGH)[0]
    assert _roles(pick, "")["diffusion_model"] == str(root / beside[0])
    pick = _picks(root, LTX25[0])[0]
    assert set(_roles(pick, "").values()) == {str(root / f) for f in (LTX25[0], *beside[1:])}


def test_a_link_that_leaves_the_release_is_not_followed(tmp_path, added):
    outside = _put(tmp_path / "elsewhere", LOW) / LOW
    root = added(_put(tmp_path / "release", HIGH, "LowNoise/readme.gguf"))
    try:
        (root / LOW).symlink_to(outside)
    except OSError:
        pytest.skip("this account may not create symlinks")
    for pick in _picks(root, HIGH):
        with pytest.raises(FileNotFoundError, match = "LowNoise"):
            v.VideoBackend._resolve_moe_partner_path(*pick, None)


@pytest.mark.parametrize("pick", ["linked/HighNoise", "inner/../release/HighNoise"])
def test_a_folder_above_that_is_really_elsewhere_is_not_read(tmp_path, added, pick):
    """The second pick is deep/release for the system, but models/release when read as text."""
    outside = _put(tmp_path.resolve() / "elsewhere", HIGH, LOW)
    root = added(_put(tmp_path / "models", "deep/inner/x.gguf", f"deep/release/{HIGH}"))
    try:
        (root / "linked").symlink_to(outside, target_is_directory = True)
        (root / "release").symlink_to(outside, target_is_directory = True)
        (root / "inner").symlink_to(root / "deep" / "inner", target_is_directory = True)
    except OSError:
        pytest.skip("this account may not create symlinks")
    name = Path(HIGH).name
    for picked in (f"{root}/{pick}", f"{root}/{pick}/{name}"):
        if not Path(picked).exists():
            pytest.skip("Windows drops '..' before it follows the link")
        assert local_partner(picked, name) is None
        assert companion_folder(picked, LOW) is None


def test_the_release_folder_and_hub_picks_are_unchanged(tmp_path, added, monkeypatch):
    root = added(_put(tmp_path / "release", *WAN, *LTX25))
    assert set(_roles((str(root), HIGH), "").values()) == {str(root / HIGH), str(root / LOW)}
    assert set(_roles((str(root), LTX25[0]), "").values()) == {str(root / f) for f in LTX25}
    monkeypatch.chdir(root)
    files = native.native_files(
        v._detect_load_family("", HIGH, None), "QuantStack/Wan2.2-T2V-A14B-GGUF", HIGH
    )
    assert [f.repo for f in files[:2]] == ["QuantStack/Wan2.2-T2V-A14B-GGUF"] * 2


def test_minimax_h3_takes_its_files_from_the_folder_above_too(tmp_path, added):
    from core.inference.video_minimax_h3 import H3_AUDIO_VAE, H3_VIDEO_VAE, h3_text_encoder_filename

    name = "MiniMax-H3-UD-Q4_K_XL.gguf"
    rest = (h3_text_encoder_filename(name), H3_VIDEO_VAE, H3_AUDIO_VAE)
    root = added(_put(tmp_path / "release", f"gguf/{name}", *rest))
    asked = v.VideoBackend._h3_native_requests(str(root / "gguf"), name, rest[0])
    assert asked == ((str(root / "gguf"), name), *((str(root), other) for other in rest))


@pytest.mark.parametrize("files", [(HIGH, LOW), LTX25], ids = ["wan", "ltx-2.5"])
def test_a_changed_companion_is_a_new_load(tmp_path, added, files):
    root = added(_put(tmp_path / "release", *files))
    for pick in _picks(root, files[0]):
        fam = v._detect_load_family("", pick[1], None)
        seen = same_media_load._on_disk(*pick, fam)
        assert {Path(entry[0]) for entry in seen} == {root / name for name in files}
        with open(root / files[-1], "ab") as changed:
            changed.write(b"x")
        assert same_media_load._on_disk(*pick, fam) != seen


def test_both_experts_are_counted_when_a_load_is_sized(tmp_path, added, monkeypatch):
    from core.inference import video_cpu_host

    fp8 = [name.replace("Q4_K_M.gguf", "fp8_scaled.safetensors") for name in (HIGH, LOW)]
    root = added(_put(tmp_path / "release", *fp8))
    (root / fp8[1]).write_bytes(b"x" * 5000)
    fam = v._detect_load_family("", HIGH, None)
    monkeypatch.setattr("core.inference.diffusion_comfy_quant.comfy_fp8_storage", lambda _: True)
    size = video_cpu_host.single_file_packed_gb(fam, *_picks(root, fp8[0])[0])
    assert size == pytest.approx(5004 / 1e9)


def test_both_experts_are_counted_beside_a_chat_model(tmp_path, added, monkeypatch):
    from core.inference import diffusion_component_sizes, diffusion_memory, gpu_residency

    root, sized = added(_put(tmp_path / "release", *WAN)), []
    monkeypatch.setattr(
        diffusion_component_sizes, "video_components_gb", lambda *_a, **_k: (1, 1, 1)
    )
    monkeypatch.setattr(
        diffusion_memory, "file_size_mib", lambda path: sized.append(Path(path)) or 1
    )
    for folder, name in _picks(root, HIGH):
        request = SimpleNamespace(
            model_path = folder,
            gguf_filename = name,
            model_kind = "gguf",
            family_override = None,
            display_repo_id = None,
            base_repo = None,
        )
        assert gpu_residency._video_need(request, None) is not None
    assert sized == [root / HIGH, root / LOW] * 2
