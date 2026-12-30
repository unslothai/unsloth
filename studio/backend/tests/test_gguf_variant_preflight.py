# SPDX-License-Identifier: AGPL-3.0-only

from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

import core.inference.llama_cpp as llama_cpp
import utils.hf_cache_settings as hf_cache_settings
import utils.models.model_config as mc
from utils.models.model_config import GgufVariantInfo, ModelConfig

REPO = "unsloth/Llama-3.2-1B-Instruct-GGUF"

REPO_FILES = [
    "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    "Llama-3.2-1B-Instruct-Q8_0.gguf",
]

VARIANTS = [
    GgufVariantInfo(filename = "Llama-3.2-1B-Instruct-Q4_K_M.gguf", quant = "Q4_K_M", size_bytes = 100),
    GgufVariantInfo(filename = "Llama-3.2-1B-Instruct-Q8_0.gguf", quant = "Q8_0", size_bytes = 200),
]


@pytest.fixture
def remote_gguf_repo(monkeypatch):
    monkeypatch.setattr(
        mc, "detect_gguf_model_remote", lambda identifier, hf_token = None: VARIANTS[0].filename
    )
    monkeypatch.setattr(
        mc, "list_gguf_variants", lambda identifier, hf_token = None: (list(VARIANTS), False)
    )
    monkeypatch.setattr(
        huggingface_hub, "list_repo_files", lambda repo_id, token = None: list(REPO_FILES)
    )
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda *, include_denied = False: "/fake/llama-server"),
    )
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kwargs: None)


@pytest.fixture
def hub_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hf_cache_settings, "get_hf_cache_paths", lambda: SimpleNamespace(hub_cache = tmp_path)
    )
    return tmp_path


def _cached(
    root: Path,
    name: str,
    payload: bytes = b"cached",
) -> Path:
    snapshot = root / f"models--{REPO.replace('/', '--')}" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True, exist_ok = True)
    path = snapshot / name
    path.write_bytes(payload)
    return path


def test_unknown_variant_rejected_before_load(remote_gguf_repo):
    with pytest.raises(ValueError) as exc_info:
        ModelConfig.from_identifier(REPO, gguf_variant = "NOPE_Q9")
    msg = str(exc_info.value)
    assert "NOPE_Q9" in msg
    assert "Q4_K_M" in msg and "Q8_0" in msg


def _info(*names, size = 100):
    lfs = SimpleNamespace(sha256 = "AB" * 32)
    files = [SimpleNamespace(rfilename = name, size = size, lfs = lfs) for name in names]
    return SimpleNamespace(sha = "a" * 40, siblings = files, tags = [], gated = False)


@pytest.mark.parametrize(
    "variant, listed, asked", [("Q8_0", REPO_FILES, 0), ("Q8_0", REPO_FILES[:1], 1)]
)
def test_a_file_list_already_read_is_not_asked_for_again(
    remote_gguf_repo, monkeypatch, variant, listed, asked
):
    calls = []
    monkeypatch.setattr(huggingface_hub, "model_info", lambda *_a, **_kw: _info(*listed))
    monkeypatch.setattr(
        huggingface_hub, "list_repo_files", lambda *a, **_kw: calls.append(a) or list(REPO_FILES)
    )
    with mc.shared_hub_model_info():
        mc._hub_model_info(REPO)
        assert ModelConfig.from_identifier(REPO, gguf_variant = variant).gguf_variant == variant
    assert len(calls) == asked


@pytest.mark.parametrize("folder, asked", [("", 0), ("sub", 0), ("missing", 1)])
def test_the_audio_listing_uses_the_file_list_already_read(monkeypatch, folder, asked):
    from core.inference.audio_cpp_models import RepoFile, _hub_listing

    calls = []
    monkeypatch.setattr(huggingface_hub, "model_info", lambda *_a, **_kw: _info("sub/b", "a"))
    monkeypatch.setattr(
        huggingface_hub.HfApi, "list_repo_tree", lambda self, *a, **_kw: calls.append(a) or []
    )
    with mc.shared_hub_model_info():
        mc._hub_model_info(REPO)
        files = _hub_listing(REPO, folder, None)
    want = [name for name in ("a", "sub/b") if name.startswith(folder)]
    assert files == [RepoFile(name, 100, "ab" * 32) for name in want]
    assert len(calls) == asked


def test_known_variant_accepted(remote_gguf_repo):
    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")
    assert config is not None
    assert config.is_gguf
    assert config.gguf_variant == "Q8_0"


@pytest.mark.parametrize("engine", ["auto", "strata"])
@pytest.mark.parametrize("operation", ["validate", "load"])
def test_only_the_default_gguf_engine_needs_llama_server(
    remote_gguf_repo, monkeypatch, engine, operation
):
    import asyncio
    from contextlib import nullcontext

    from fastapi import HTTPException
    from models.inference import LoadRequest, ValidateModelRequest
    from routes import inference as api

    class ResolvedStrataModel(BaseException):
        pass

    async def unchanged(request):
        return request

    async def engine_options(request, config, hf_token):
        assert request.engine == "strata"
        assert config.identifier == REPO and config.gguf_variant == "Q4_K_M"
        assert config.is_gguf and not config.is_local
        raise ResolvedStrataModel()

    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda **kwargs: None),
    )
    monkeypatch.setattr(llama_cpp, "_hf_offline_if_unreachable_for", lambda *args: nullcontext())
    monkeypatch.setattr(
        api, "_resolve_model_identifier_for_request", lambda *a, **k: (REPO, REPO, False)
    )
    monkeypatch.setattr(api, "_managed_engine_request", unchanged)
    monkeypatch.setattr(api, "_managed_engine_options", engine_options)
    monkeypatch.setattr(api, "resolve_effective_chat_template_override", lambda *a, **k: None)
    monkeypatch.setattr(api, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False))
    monkeypatch.setattr(
        api, "get_inference_backend", lambda: SimpleNamespace(active_model_name = None)
    )
    monkeypatch.setattr(api, "_classify_diffusion_gguf", lambda config: False)
    context = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(llama_parallel_slots = 1)))
    if operation == "validate":
        request = ValidateModelRequest(model_path = REPO, gguf_variant = "Q4_K_M", engine = engine)
        response = api.validate_model(request, context, current_subject = "test-user")
    else:
        request = LoadRequest(model_path = REPO, gguf_variant = "Q4_K_M", engine = engine)
        response = api._load_model_impl(request, context, current_subject = "test-user")
    if engine == "strata":
        with pytest.raises(ResolvedStrataModel):
            asyncio.run(response)
    else:
        with pytest.raises(HTTPException, match = "llama-server") as exc:
            asyncio.run(response)
        assert exc.value.status_code == 400


def test_variant_match_is_case_insensitive(remote_gguf_repo):
    config = ModelConfig.from_identifier(REPO, gguf_variant = "q4_k_m")
    assert config is not None
    assert config.gguf_variant == "q4_k_m"


@pytest.mark.parametrize("variant", ["Q4_K_M", "weights/model-Q4_K_M"])
def test_strata_resolves_nested_gguf_alias(remote_gguf_repo, monkeypatch, variant):
    from core.inference.managed_engine import validate_model

    filename = "weights/model-Q4_K_M.gguf"
    variant_info = GgufVariantInfo(filename = filename, quant = "weights/model-Q4_K_M", size_bytes = 100)
    monkeypatch.setattr(mc, "detect_gguf_model_remote", lambda *a, **kw: filename)
    monkeypatch.setattr(mc, "list_gguf_variants", lambda *a, **kw: ([variant_info], False))
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **kw: [filename])
    config = ModelConfig.from_identifier(REPO, gguf_variant = variant, require_llama_server = False)
    options = validate_model(config, engine = "strata")
    assert options["gguf_file"] == filename


def test_variant_only_in_verified_local_cache_accepted(remote_gguf_repo, monkeypatch, tmp_path):
    cached = tmp_path / "Llama-3.2-1B-Instruct-OLD_Q2.gguf"
    cached.write_bytes(b"cached")
    monkeypatch.setattr(
        llama_cpp,
        "cached_gguf_for_load",
        lambda repo, variant, **kwargs: str(cached),
    )
    config = ModelConfig.from_identifier(REPO, gguf_variant = "OLD_Q2")
    assert config is not None
    assert config.gguf_variant == "OLD_Q2"


def test_cache_escape_uses_size_verified_predicate(remote_gguf_repo, monkeypatch):
    calls = {}

    def fake_cached_gguf_for_load(repo, variant, **kwargs):
        calls["repo"] = repo
        calls["kwargs"] = kwargs
        return None

    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", fake_cached_gguf_for_load)
    with pytest.raises(ValueError):
        ModelConfig.from_identifier(REPO, gguf_variant = "OLD_Q2")
    assert calls["repo"] == REPO
    assert calls["kwargs"].get("verify_sizes") is True


def test_variant_matching_uncollapsed_repo_file_accepted(remote_gguf_repo, monkeypatch):
    # Shards collapse to one GgufVariantInfo; preflight must still match every repo file like the load.
    monkeypatch.setattr(
        huggingface_hub,
        "list_repo_files",
        lambda repo_id, token = None: [
            "Llama-3.2-1B-Instruct-Q4_K_M-00001-of-00002.gguf",
            "Llama-3.2-1B-Instruct-Q4_K_M-00002-of-00002.gguf",
        ],
    )
    config = ModelConfig.from_identifier(REPO, gguf_variant = "00002-of-00002")
    assert config is not None
    assert config.gguf_variant == "00002-of-00002"


def test_listing_unavailable_skips_check(remote_gguf_repo, monkeypatch):
    def boom(repo_id, token = None):
        raise ConnectionError("hub unreachable")

    monkeypatch.setattr(huggingface_hub, "list_repo_files", boom)
    config = ModelConfig.from_identifier(REPO, gguf_variant = "NOPE_Q9")
    assert config is not None
    assert config.gguf_variant == "NOPE_Q9"


def test_no_variant_still_autoselects(remote_gguf_repo):
    config = ModelConfig.from_identifier(REPO)
    assert config is not None
    assert config.gguf_variant in {"Q4_K_M", "Q8_0"}


def test_a_verified_cached_copy_is_carried_to_the_load(remote_gguf_repo, monkeypatch, hub_cache):
    name = "Llama-3.2-1B-Instruct-Q8_0.gguf"
    cached = _cached(hub_cache, name)
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(cached))

    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")
    assert config.gguf_verified == (
        REPO,
        "Q8_0",
        str(cached),
        ((name, cached.stat().st_size),),
    )


def test_a_verified_cached_copy_uses_a_projector_beside_it(
    remote_gguf_repo, monkeypatch, hub_cache
):
    name = "Llama-3.2-1B-Instruct-Q8_0.gguf"
    cached = _cached(hub_cache, name)
    projector = cached.parent / "mmproj-F16.gguf"
    projector.write_bytes(b"mmproj")
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(cached))

    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")

    assert config.is_vision is True
    # Only for the training guard; the launch resolves its own projector beside the weight.
    assert config.gguf_local_mmproj_file == str(projector.resolve())
    assert config.gguf_mmproj_file is None


def test_a_verified_cached_copy_uses_its_repo_root_projector(
    remote_gguf_repo, monkeypatch, hub_cache
):
    name = "Llama-3.2-1B-Instruct-Q8_0.gguf"
    cached = _cached(hub_cache, name)
    projector = cached.parent.parent.parent / "mmproj-F16.gguf"
    projector.write_bytes(b"mmproj")
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(cached))

    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")

    assert config.is_vision is True
    assert config.gguf_local_mmproj_file == str(projector.resolve())
    assert config.gguf_mmproj_file is None


def test_audio_only_repo_root_projector_still_triggers_companion_loading(
    remote_gguf_repo, monkeypatch, hub_cache
):
    name = "Llama-3.2-1B-Instruct-Q8_0.gguf"
    cached = _cached(hub_cache, name)
    projector = cached.parent.parent.parent / "mmproj-F16.gguf"
    projector.write_bytes(b"audio")
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(cached))
    monkeypatch.setattr(mc, "mmproj_accepts_image", lambda _path: False)

    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")

    assert config.is_vision is True
    assert config.gguf_mmproj_file is None


def test_a_sibling_repos_projector_is_not_borrowed(remote_gguf_repo, monkeypatch, hub_cache):
    name = "Llama-3.2-1B-Instruct-Q8_0.gguf"
    cached = _cached(hub_cache, name)
    sibling = hub_cache / "models--someone--Other-GGUF"
    sibling.mkdir()
    (sibling / "mmproj-F16.gguf").write_bytes(b"mmproj")
    (hub_cache / "mmproj-F16.gguf").write_bytes(b"mmproj")
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(cached))

    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")

    assert config.gguf_local_mmproj_file is None
    assert config.is_vision is False


def test_nothing_is_named_before_a_quant_of_the_repo_is_cached(
    remote_gguf_repo, monkeypatch, hub_cache
):
    repo_root = hub_cache / f"models--{REPO.replace('/', '--')}"
    repo_root.mkdir()
    (repo_root / "mmproj-F16.gguf").write_bytes(b"mmproj")
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: None)

    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")

    assert config.gguf_verified is None
    assert config.gguf_local_mmproj_file is None
    assert config.is_vision is False


def test_a_published_projector_does_not_reach_the_local_lookup(
    remote_gguf_repo, monkeypatch, hub_cache
):
    name = "Llama-3.2-1B-Instruct-Q8_0.gguf"
    cached = _cached(hub_cache, name)
    (cached.parent.parent.parent / "mmproj-F16.gguf").write_bytes(b"mmproj")
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(cached))
    monkeypatch.setattr(
        mc, "list_gguf_variants", lambda identifier, hf_token = None: (list(VARIANTS), True)
    )

    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")

    assert config.is_vision is True
    assert config.gguf_local_mmproj_file is None


def test_every_shard_of_a_verified_cached_copy_is_measured(
    remote_gguf_repo, monkeypatch, hub_cache
):
    shards = {
        f"Llama-3.2-1B-Instruct-Q8_0-0000{n}-of-00003.gguf": b"x" * (10 + n) for n in (1, 2, 3)
    }
    written = {name: _cached(hub_cache, name, payload) for name, payload in shards.items()}
    main = written["Llama-3.2-1B-Instruct-Q8_0-00001-of-00003.gguf"]
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(main))

    config = ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0")
    assert config.gguf_verified == (
        REPO,
        "Q8_0",
        str(main),
        tuple(sorted((name, len(payload)) for name, payload in shards.items())),
    )


def test_a_cached_copy_outside_the_variant_set_is_not_carried(
    remote_gguf_repo, monkeypatch, hub_cache
):
    loose = hub_cache / "Llama-3.2-1B-Instruct-Q8_0.gguf"
    loose.write_bytes(b"cached")
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(loose))

    assert ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0").gguf_verified is None


def test_a_verified_cached_copy_settles_the_variant_without_a_second_listing(
    remote_gguf_repo, monkeypatch, tmp_path
):
    listings = []
    cached = tmp_path / "old.gguf"
    cached.write_bytes(b"cached")

    def counting_list_repo_files(repo_id, token = None):
        listings.append(repo_id)
        return list(REPO_FILES)

    monkeypatch.setattr(huggingface_hub, "list_repo_files", counting_list_repo_files)
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: str(cached))

    config = ModelConfig.from_identifier(REPO, gguf_variant = "OLD_Q2")
    assert config.gguf_variant == "OLD_Q2"
    assert listings == [], "a verified cached file still cost a repo listing"

    listings.clear()
    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", lambda repo, variant, **kw: None)
    with pytest.raises(ValueError, match = "OLD_Q2"):
        ModelConfig.from_identifier(REPO, gguf_variant = "OLD_Q2")
    assert listings == [REPO]


def test_the_auto_selected_variant_carries_its_own_verified_copy(
    remote_gguf_repo, monkeypatch, hub_cache
):
    asked = []

    def fake_cached_gguf_for_load(repo, variant, **kw):
        asked.append((repo, variant, kw.get("verify_sizes")))
        return str(_cached(hub_cache, f"Llama-3.2-1B-Instruct-{variant}.gguf"))

    monkeypatch.setattr(llama_cpp, "cached_gguf_for_load", fake_cached_gguf_for_load)

    config = ModelConfig.from_identifier(REPO)
    assert config.gguf_variant in {"Q4_K_M", "Q8_0"}
    assert asked == [(REPO, config.gguf_variant, True)]
    name = f"Llama-3.2-1B-Instruct-{config.gguf_variant}.gguf"
    cached = hub_cache / f"models--{REPO.replace('/', '--')}" / "snapshots" / ("a" * 40) / name
    assert config.gguf_verified == (
        REPO,
        config.gguf_variant,
        str(cached),
        ((name, cached.stat().st_size),),
    )


def test_nothing_is_carried_when_no_cached_copy_verifies(remote_gguf_repo):
    assert ModelConfig.from_identifier(REPO, gguf_variant = "Q8_0").gguf_verified is None
    assert ModelConfig.from_identifier(REPO).gguf_verified is None


QWEN_LOWERCASE_VARIANTS = [
    GgufVariantInfo(
        filename = f"qwen2.5-7b-instruct-{quant}-00001-of-0000{shards}.gguf",
        quant = quant,
        size_bytes = size,
    )
    for quant, shards, size in [
        ("fp16", 4, 15_237_853_600),
        ("q8_0", 3, 8_098_525_600),
        ("q6_k", 2, 6_254_197_600),
        ("q5_k_m", 2, 5_444_831_600),
        ("q4_k_m", 2, 4_683_073_600),
        ("q2_k", 1, 3_015_940_000),
    ]
]


def test_no_variant_autoselects_a_lowercase_quant_over_the_first_listed(
    remote_gguf_repo, monkeypatch
):
    monkeypatch.setattr(
        mc,
        "list_gguf_variants",
        lambda identifier, hf_token = None: (list(QWEN_LOWERCASE_VARIANTS), False),
    )
    filenames = [v.filename for v in QWEN_LOWERCASE_VARIANTS]
    assert mc._pick_best_gguf(filenames) == "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    assert ModelConfig.from_identifier("Qwen/Qwen2.5-7B-Instruct-GGUF").gguf_variant == "q4_k_m"


def test_no_variant_autoselect_matches_whole_quant_labels():
    assert mc._pick_best_gguf(["m-Q6_K_P.gguf", "m-IQ4_XS.gguf"]) == "m-IQ4_XS.gguf"
