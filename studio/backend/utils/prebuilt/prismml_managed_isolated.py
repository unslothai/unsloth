# SPDX-License-Identifier: AGPL-3.0-only
"""Private isolated managed install validation, never a production rollout.

Only the exact source checkout/home/loopback and pinned fixture are accepted.
Named execution requires a separate explicit isolated opt-in. Generic managed owner transactions, archive
verification and runtime probes are unchanged. No physical PCI mapping or
mixed-runtime capacity is granted by this test.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import sys

from utils.prebuilt import runtime_catalog
from utils.prebuilt.prismml_windows_host import HostCandidate, probe_candidate_host

OPT_IN_ENV = "UNSLOTH_PRISMML_MANAGED_ISOLATED"
OPT_IN_VALUE = "prism-b12220-41c86f7"
_ROOT = Path("private-qualification-not-distributed")
ROOT = _ROOT / "studio-test"
CODE_ROOT = _ROOT / "source-test" / "studio"
_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "fixtures"
    / "prismml-windows-vulkan-candidate.review.json"
)
_FIXTURE_SHA256 = "f628c8864607ed40011b7351d6af564084c8f979e8d4e4cecd56619e9c3327ca"
_ARTIFACT_SHA = "fe9bb194abcd7ac9cbaed7e2c35154fa481af5fedd022ecfbf23fc6bb1291009"
_ARMED = False
_EXPECTED_HOST = HostCandidate(0x1002, 0x747E, "gfx1101", "32.0.32031.5009", "2.0.416")


def _fail():
    raise RuntimeError("Private isolated PrismML managed test requirements are not satisfied")


def _same(value, expected):
    try:
        path = Path(value).resolve(strict = True)
        return path == Path(expected).absolute()
    except (TypeError, OSError, ValueError, RuntimeError):
        return False


def _paths_match():
    return (
        ROOT.is_absolute()
        and CODE_ROOT.is_absolute()
        and sys.platform == "win32"
        and os.environ.get(OPT_IN_ENV) == OPT_IN_VALUE
        and _same(os.environ.get("UNSLOTH_HOME"), ROOT)
        and _same(os.environ.get("UNSLOTH_STUDIO_HOME"), ROOT / "studio")
        and _same(os.environ.get("UNSLOTH_STUDIO_APP"), CODE_ROOT)
        and _same(
            __file__, CODE_ROOT / "backend" / "utils" / "prebuilt" / "prismml_managed_isolated.py"
        )
        and _same(os.environ.get("UNSLOTH_LLAMA_CPP_PATH"), ROOT / "llama.cpp")
    )


def active():
    return _ARMED and _paths_match()


def load_catalog():
    if not active():
        _fail()
    data = _FIXTURE.read_bytes()
    if hashlib.sha256(data).hexdigest() != _FIXTURE_SHA256:
        _fail()
    record = json.loads(data)
    if record.get("status") != "candidate_only_not_managed_approved":
        _fail()
    catalog = runtime_catalog.parse_catalog(json.dumps(record["catalog_manifest_fixture"]))
    if (
        len(catalog.distributions) != 1
        or len(catalog.distributions[0].releases) != 1
        or not exact_release(catalog.distributions[0].releases[0])
    ):
        _fail()
    return catalog


def exact_release(release):
    return (
        release.key == "prism-b12220-41c86f7-win-x64-vulkan"
        and release.tag == OPT_IN_VALUE
        and release.source_revision == "41c86f7d6d0ab27c5d0529958d7ee7aa3091309f"
        and release.platform == "windows"
        and release.architecture == "x64"
        and release.accelerator == "vulkan"
        and release.device_families == ("gfx1101",)
        and release.qualification.driver == "32.0.32031.5009"
        and len(release.artifacts) == 1
        and release.artifacts[0].sha256 == _ARTIFACT_SHA
    )


def fresh_host():
    if probe_candidate_host() != _EXPECTED_HOST:
        _fail()


def arm_if_requested(*, host, port, cloudflare, secure, enable_tools, api_only, parallel):
    global _ARMED
    _ARMED = False
    if OPT_IN_ENV not in os.environ:
        return
    if not (
        _paths_match()
        and host == "127.0.0.1"
        and port == 8917
        and cloudflare is False
        and not secure
        and enable_tools is False
        and not api_only
        and parallel == 1
    ):
        _fail()
    fresh_host()
    _ARMED = True
    try:
        load_catalog()
    except Exception:
        _ARMED = False
        raise


def host_tuple():
    if not active():
        _fail()
    return "windows", "x64", {"vulkan"}, {"gfx1101"}


def deny_network_exposure():
    if active():
        _fail()


def deny_local_changes():
    if active():
        _fail()


def require_version(version, build):
    if active() and (build != 12220 or "commit 41c86f7d6" not in version):
        _fail()


def require_exact_device(release, evidence):
    if not active() or not exact_release(release):
        return False
    rows = evidence.device_rows
    if (
        evidence.build != 12220
        or evidence.device_count != 1
        or not isinstance(rows, tuple)
        or len(rows) != 1
        or not isinstance(rows[0], tuple)
        or len(rows[0]) != 2
        or rows[0][0] != "Vulkan0"
        or not isinstance(rows[0][1], str)
        or not re.fullmatch(r"AMD Radeon RX 7800 XT(?: \(\d+ MiB, \d+ MiB free\))?", rows[0][1])
    ):
        _fail()
    # No display-name architecture inference: independently identified sole
    # visible Vulkan vendor/device ID + exact Windows and Vulkan drivers.
    # No cross-runtime physical address or capacity claim is made.
    fresh_host()
    return True


# Separate opt-in for actual GPU model execution, never implied by managed installation.
LAUNCH_OPT_IN_ENV = "UNSLOTH_PRISMML_MANAGED_LAUNCH"
_CACHE = (
    ROOT
    / "downloaded-models"
    / "hub"
    / "models--prism-ml--Ternary-Bonsai-2-2B-gguf"
    / "snapshots"
    / "a6032a5089ac27e96be3a80c7b42d1ad0bd89887"
)
MODEL_FILE = _CACHE / "Ternary-Bonsai-2-2B-PQ2_0.gguf"
MODEL_SIZE = 517312992
MODEL_SHA = "d5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928"
PROJECTOR_FILE = _CACHE / "Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf"
PROJECTOR_SIZE = 364664352
PROJECTOR_SHA = "ac9934e8d7966d0d62442c202ec8fdad99a045dea79366c1a4a246a46f5c0533"


def launch_active():
    return active() and os.environ.get(LAUNCH_OPT_IN_ENV) == OPT_IN_VALUE


def require_profile(profile_id):
    if not launch_active():
        _fail()
    from utils import llama_runtime_profiles as profiles
    from utils.prebuilt import runtime_archive

    catalog = load_catalog()
    release = catalog.distributions[0].releases[0]
    key = profiles.get_named_runtime_key(profile_id)
    registry = profiles.read_registry()
    entry = registry["entries"].get(profile_id, {})
    instance = registry["instances"].get(key.instance_id, {})
    validation = instance.get("validation_record", {})
    expected_root = ROOT / "studio" / "llama-runtime-profiles" / "instances" / key.instance_id
    if (
        entry.get("kind") != "managed"
        or entry.get("active_instance_id") != key.instance_id
        or entry.get("approval_generation") != key.approval_generation
        or instance.get("kind") != "managed"
        or instance.get("owning_profile_uuid") != profile_id
        or instance.get("artifact_key_if_managed") != release.key
        or validation.get("source") != "owner_approved_managed"
        or validation.get("distribution_id") != "prismml"
        or validation.get("content_digest") != runtime_catalog.release_content_fingerprint(release)
        or validation.get("artifact_digest")
        != runtime_catalog.release_fingerprint(release, catalog.version)
        or validation.get("source_revision") != release.source_revision
        or validation.get("accelerator") != "vulkan"
        or validation.get("catalog_version") != catalog.version
        or instance.get("bundle_digest") != key.bundle_digest
        or key.relative_executable != "llama-server.exe"
        or not _same(key.canonical_root, expected_root)
        or instance.get("last_probe", {}).get("build") != 12220
    ):
        _fail()
    runtime_archive.verify_reviewed_bundle(release, expected_root)
    return key


def _verify_model(path, expected, size, digest):
    try:
        actual = Path(path).resolve(strict = True)
        wanted = Path(expected).resolve(strict = True)
        if (
            actual != wanted
            or not actual.is_relative_to(ROOT.resolve(strict = True))
            or actual.stat().st_size != size
        ):
            _fail()
        with actual.open("rb") as handle:
            sha = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                sha.update(chunk)
            if sha.hexdigest() != digest:
                _fail()
    except (OSError, ValueError, TypeError):
        _fail()


def require_launch(runtime, intent):
    if not launch_active():
        _fail()
    key = runtime.key.approved_key
    if require_profile(key.profile_id) != key or not _same(
        runtime.executable, Path(key.canonical_root) / "llama-server.exe"
    ):
        _fail()
    _verify_model(intent.gguf_path, MODEL_FILE, MODEL_SIZE, MODEL_SHA)
    if intent.mmproj_path is not None:
        _verify_model(intent.mmproj_path, PROJECTOR_FILE, PROJECTOR_SIZE, PROJECTOR_SHA)
    if (
        not 0 < intent.n_ctx <= 2048
        or intent.n_parallel != 1
        or intent.gpu_layers == 0
        or intent.tensor_split
        or intent.extra_args
        or intent.speculative_type not in (None, "none", "off")
        or getattr(intent, "cpu_fallback", False)
        or getattr(intent, "tensor_parallel", False)
        or getattr(intent, "n_cpu_moe", 0)
        or any(
            getattr(intent, name, None)
            for name in (
                "mtp_draft_path",
                "dspark_draft_path",
                "dflash_draft_path",
                "gguf_lora_path",
                "engram_precision",
                "audio_codec_path",
            )
        )
    ):
        _fail()
    if intent.gpu_ids and (
        tuple(intent.gpu_ids) != (0,)
        or intent.expected_gpu_index_kind != "vulkan"
        or intent.gpu_ids_are_vulkan_ordinals is not True
    ):
        _fail()
    fresh_host()


def require_spawn(intent, argv, env):
    """Recheck the effective projector after all placement/argv/env rewrites.

    The pinned local model may use only its verified Q8 projector, or none
    for an explicitly text-only load. Do not let a fit-selected sibling,
    remote projector, inherited override, or automatic discovery widen this
    private qualification. Stock launch arguments are unaffected.
    """
    if not launch_active():
        _fail()
    if any(
        name.upper() in {"LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL", "LLAMA_ARG_MMPROJ_AUTO"}
        and str(value).strip()
        for name, value in env.items()
    ):
        _fail()
    projectors = []
    args = iter(argv[1:])
    for token in args:
        flag, equals, value = token.partition("=")
        if flag in ("--mmproj-url", "-mmu", "--mmproj-auto"):
            _fail()
        if flag in ("--mmproj", "-mm"):
            path = value if equals else next(args, None)
            if not path or path.startswith("-"):
                _fail()
            projectors.append(path)
        if flag == "--no-mmproj" and intent.mmproj_path and not intent.disable_vision:
            _fail()
    if intent.mmproj_path and not intent.disable_vision:
        if len(projectors) != 1:
            _fail()
        _verify_model(projectors[0], PROJECTOR_FILE, PROJECTOR_SIZE, PROJECTOR_SHA)
    elif projectors or "--no-mmproj-auto" not in argv:
        _fail()


def qualified_cached_profile_ids():
    """Only this isolated exact verified cache/profile; never auto-select a runtime."""
    if not launch_active():
        return []
    try:
        _verify_model(MODEL_FILE, MODEL_FILE, MODEL_SIZE, MODEL_SHA)
        _verify_model(PROJECTOR_FILE, PROJECTOR_FILE, PROJECTOR_SIZE, PROJECTOR_SHA)
        fresh_host()
        from utils import llama_runtime_profiles as profiles

        result = []
        for profile_id in profiles.read_registry()["entries"]:
            try:
                require_profile(profile_id)
            except (RuntimeError, ValueError, OSError):
                continue
            result.append(profile_id)
        return result
    except (RuntimeError, ValueError, OSError):
        return []
