# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import json
import os
import sys
import time
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from core.inference import diffusion_own_weights as own  # noqa: E402
from core.inference.diffusion_families import _FAMILIES, family_prequant_repo  # noqa: E402
from core.inference.diffusion_original_weights import ORIGINAL_WEIGHTS  # noqa: E402
from core.inference.diffusion_te_prequant import te_base_equivalent  # noqa: E402
from core.inference.video_families import (  # noqa: E402
    _FAMILIES as _VIDEO_FAMILIES,
    video_family_prequant_repo,
)


def _cases():
    for select, families in (
        (family_prequant_repo, _FAMILIES),
        (video_family_prequant_repo, _VIDEO_FAMILIES),
    ):
        for fam in families:
            hosted = dict(getattr(fam, "prequant_repos", ()) or ())
            bases = [fam.base_repo] if hosted else []
            if select is family_prequant_repo:
                rows = getattr(fam, "prequant_variant_repos", ()) or ()
                named = getattr(fam, "named_variant_bases", ()) or ()
                bases += [b for b in named if b.lower() in {row[0].lower() for row in rows}]
            for base in dict.fromkeys(bases):
                for scheme in ("int8", "fp8"):
                    if select(fam, scheme, base):
                        yield pytest.param(
                            select, fam, base, scheme, id = f"{base.split('/')[-1]}-{scheme}"
                        )
                        break


CASES = list(_cases())


def _weights(dtype = torch.float32) -> dict:
    gen = torch.Generator().manual_seed(7)
    out = {}
    for block in range(4):
        for layer in ("attn.to_q", "attn.to_out.0", "ff.net.0"):
            out[f"blocks.{block}.{layer}.weight"] = torch.randn(48, 48, generator = gen)
        out[f"blocks.{block}.norm.weight"] = torch.randn(48, generator = gen)
    return {name: value.to(dtype) for name, value in out.items()}


def _save(
    folder: Path,
    weights: dict,
    shards: int = 1,
) -> None:
    folder.mkdir(parents = True, exist_ok = True)
    if shards == 1:
        save_file(weights, folder / "diffusion_pytorch_model.safetensors")
        return
    names, where = list(weights), {}
    for i in range(shards):
        part = f"diffusion_pytorch_model-{i + 1:05d}-of-{shards:05d}.safetensors"
        save_file({n: weights[n] for n in names[i::shards]}, folder / part)
        where.update(dict.fromkeys(names[i::shards], part))
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": where}))


def _tuned(names) -> dict:
    weights = _weights()
    for name in names:
        weights[name] = weights[name] + 0.01 * torch.randn(
            weights[name].shape, generator = torch.Generator().manual_seed(1)
        )
    return weights


def _lora_merged() -> dict:
    weights = _weights()
    gen = torch.Generator().manual_seed(2)
    for name in weights:
        if "attn.to_q" in name:
            weights[name] += (
                0.01 * torch.randn(48, 2, generator = gen) @ torch.randn(2, 48, generator = gen)
            )
    return weights


def _bin(folder: Path) -> None:
    folder.mkdir(parents = True)
    torch.save(_tuned(_weights()), folder / "diffusion_pytorch_model.bin")


def _lacks_a_shard(folder: Path) -> None:
    _save(folder, _weights(), 3)
    (folder / "diffusion_pytorch_model-00002-of-00003.safetensors").unlink()


COPIES = {
    "copy": lambda folder: _save(folder, _weights()),
    "other shards": lambda folder: _save(folder, _weights(), 3),
    "saved in 16 bit": lambda folder: _save(folder, _weights(torch.bfloat16)),
    "config only": lambda folder: folder.mkdir(parents = True),
}
FINE_TUNES = {
    "fine-tune": lambda folder: _save(folder, _tuned(_weights())),
    "fine-tune in 16 bit": lambda folder: _save(
        folder, {n: w.to(torch.bfloat16) for n, w in _tuned(_weights()).items()}, 2
    ),
    "merged LoRA": lambda folder: _save(folder, _lora_merged()),
    "one block trained": lambda folder: _save(folder, _tuned(["blocks.3.attn.to_q.weight"])),
    "norms trained": lambda folder: _save(folder, _tuned(["blocks.2.norm.weight"])),
    "other layers": lambda folder: _save(folder, {**_weights(), "extra.weight": torch.ones(4)}),
    "bin files": _bin,
    "lacks a shard": _lacks_a_shard,
}


@pytest.fixture(autouse = True)
def _own_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("core.inference.diffusion_compile_cache.cache_root", lambda: tmp_path / "c")
    own._DIGESTS.clear()


def _publish(tmp_path, monkeypatch, base: str, *folders: str) -> None:
    _save(tmp_path / "published", _weights())
    digest = own.weights_digest([tmp_path / "published/diffusion_pytorch_model.safetensors"])
    monkeypatch.setitem(
        ORIGINAL_WEIGHTS, base.lower(), dict.fromkeys(folders, digest[: own._DIGEST_CHARS])
    )


def test_every_hosted_model_has_its_weights_listed():
    assert len(CASES) >= 18
    for case in CASES:
        base = case.values[2]
        folders = ORIGINAL_WEIGHTS.get(base.lower(), {})
        assert any(
            "transformer" in folder for folder in folders
        ), f"{base}: add weights_digest of its transformer to diffusion_original_weights.py"


@pytest.mark.parametrize("select,fam,base,scheme", CASES)
def test_only_a_copy_gets_the_hosted_file(tmp_path, monkeypatch, select, fam, base, scheme):
    hosted = select(fam, scheme, base)
    folders = [f for f in ORIGINAL_WEIGHTS[base.lower()] if "transformer" in f]
    _publish(tmp_path, monkeypatch, base, *folders)
    for kinds, expected in ((COPIES, hosted), (FINE_TUNES, None)):
        for kind, write in kinds.items():
            root = tmp_path / kind / base.split("/")[-1]
            for folder in folders[:-1]:
                COPIES["copy"](root / folder)
            write(root / folders[-1])
            assert select(fam, scheme, str(root)) == expected, kind


def test_a_folder_is_read_once(tmp_path, monkeypatch):
    base = "Tongyi-MAI/Z-Image-Turbo"
    _publish(tmp_path, monkeypatch, base, "transformer")
    root = tmp_path / "mine" / "Z-Image-Turbo"
    _save(root / "transformer", _weights())
    assert not own.keeps_own_weights(str(root), base)

    reads = []
    digest = own.weights_digest
    monkeypatch.setattr(own, "weights_digest", lambda files: reads.append(files) or digest(files))
    assert not own.keeps_own_weights(str(root), base)
    own._DIGESTS.clear()
    assert not own.keeps_own_weights(str(root), base)
    assert not reads

    file = root / "transformer/diffusion_pytorch_model.safetensors"
    before = file.stat().st_mtime_ns
    _save(root / "transformer", _tuned(_weights()))
    os.utime(file, ns = (before + 10**9, before + 10**9))
    assert own.keeps_own_weights(str(root), base)
    assert len(reads) == 1


@pytest.mark.skipif(sys.platform == "win32", reason = "Windows has no change time in os.stat")
def test_a_fine_tune_copied_over_with_the_same_time_stamp(tmp_path, monkeypatch):
    base = "Tongyi-MAI/Z-Image-Turbo"
    _publish(tmp_path, monkeypatch, base, "transformer")
    root = tmp_path / "mine" / "Z-Image-Turbo"
    _save(root / "transformer", _weights())
    assert not own.keeps_own_weights(str(root), base)
    file = root / "transformer/diffusion_pytorch_model.safetensors"
    before = file.stat()
    time.sleep(0.05)
    _save(root / "transformer", _lora_merged())
    os.utime(file, ns = (before.st_atime_ns, before.st_mtime_ns))
    after = file.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert own.keeps_own_weights(str(root), base)
    own._DIGESTS.clear()
    assert own.keeps_own_weights(str(root), base)


def test_a_drive_that_returns_short_reads(tmp_path, monkeypatch):
    class Short(io.FileIO):
        def read(self, size = -1):
            return super().read(min(size, 700) if size > 0 else size)

        def readinto(self, buffer):
            return super().readinto(memoryview(buffer)[:700])

    def short_open(
        path,
        mode,
        buffering = -1,
    ):
        raw = Short(path)
        return raw if buffering == 0 else io.BufferedReader(raw)

    _save(tmp_path / "copy", _weights())
    files = [tmp_path / "copy/diffusion_pytorch_model.safetensors"]
    expected = own.weights_digest(files)
    monkeypatch.setattr(own, "open", short_open, raising = False)
    assert own.weights_digest(files) == expected


def _loaded(module: str, fam, root: Path, **more):
    from core.inference import diffusion, video

    state = diffusion._LoadState if module == "image" else video._VideoLoadState
    more = (
        {"cpu_offload": False, "kind": "pipeline", **more}
        if module == "image"
        else {"kind": "pipeline", **more}
    )
    return state(
        pipe = None,
        family = fam,
        repo_id = str(root),
        base_repo = str(root),
        device = "cpu",
        dtype = "bfloat16",
        **more,
    )


@pytest.mark.parametrize(
    "module,base",
    [("image", "Tongyi-MAI/Z-Image-Turbo"), ("video", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")],
)
def test_only_an_unclear_folder_gets_a_notice(tmp_path, monkeypatch, module, base):
    from core.inference.diffusion_prequant import take_damaged_file_notice

    _publish(tmp_path, monkeypatch, base, "transformer")
    fam = next(f for f in (*_FAMILIES, *_VIDEO_FAMILIES) if f.base_repo == base)
    for kind, write in {**COPIES, **FINE_TUNES}.items():
        root = tmp_path / kind / base.split("/")[-1]
        write(root / "transformer")
        own.keeps_own_weights(str(root), base)
        # A load clears the damaged-file note of an earlier attempt just before it starts.
        assert take_damaged_file_notice() is None
        state = _loaded(module, fam, root)
        assert bool(state.weights_notice) == (kind in ("bin files", "lacks a shard")), kind
        assert state.load_notice is None
    unclear = tmp_path / "bin files" / base.split("/")[-1]
    asked = {"transformer_quant": {"requested": "none"}}
    assert _loaded(module, fam, unclear, resolved = asked).weights_notice is None
    assert _loaded(module, fam, unclear, kind = "gguf").weights_notice is None


def test_only_the_original_name_is_compared(tmp_path):
    base = "Tongyi-MAI/Z-Image-Turbo"
    _bin(tmp_path / "renamed" / "transformer")
    assert not own.keeps_own_weights("somebody/Z-Image-Turbo", base)
    assert not own.keeps_own_weights(str(tmp_path / "renamed"), base)


def test_a_trained_text_encoder_is_kept(tmp_path, monkeypatch):
    base = "Tongyi-MAI/Z-Image-Turbo"
    _publish(tmp_path, monkeypatch, base, "transformer", "text_encoder")
    root = tmp_path / "mine" / "Z-Image-Turbo"
    _save(root / "transformer", _tuned(_weights()))
    (root / "text_encoder").mkdir()
    save_file(_weights(), root / "text_encoder/model.safetensors")
    assert te_base_equivalent(base, str(root), "text_encoder")
    save_file(_lora_merged(), root / "text_encoder/model.safetensors")
    own._DIGESTS.clear()
    assert not te_base_equivalent(base, str(root), "text_encoder")
    assert te_base_equivalent(base, str(root))


def test_the_same_values_in_every_precision():
    values = torch.randn(4096, generator = torch.Generator().manual_seed(3)) * 1e3
    raw = own._as_bf16(values.numpy().tobytes(), "F32")
    expected = values.to(torch.bfloat16).view(torch.int16).numpy().tobytes()
    assert raw == expected
    assert own._as_bf16(values.double().numpy().tobytes(), "F64") == expected
