# SPDX-License-Identifier: AGPL-3.0-only
"""Catalog-bound managed runtime and model launch authority.

Only exact reviewed release records, owner-approved immutable managed instances,
independent fresh host observations, and actual file contents confer authority.
Paths are derived from the app's managed registry, never a machine-specific
checkout or cache. Stock and unstructured/local runtime behavior stay gated.
"""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat

from utils import llama_runtime_profiles as profiles
from utils.prebuilt import runtime_catalog as catalog, runtime_archive
from utils.prebuilt import runtime_host_evidence as host_evidence


@dataclass(frozen = True)
class QualifiedProfile:
    key: profiles.RuntimeKey
    release: catalog.Release
    device: catalog.NativeDevice | None = None
    host: host_evidence.HostObservation | None = None


def require_host(release):
    from utils.prebuilt.runtime_windows_host import observe_release

    host = observe_release(release)
    if host_evidence.match_host(release, host) != "eligible":
        raise RuntimeError("Exact runtime device and driver qualification is unavailable")
    return host


def _fail(message = "Selected managed runtime is not qualified"):
    raise RuntimeError(message)


def require_profile(
    profile_id,
    *,
    manifest = None,
    verify_bytes = True,
    fresh_host = True,
):
    manifest = catalog.load_bundled_catalog() if manifest is None else manifest
    key = profiles.get_named_runtime_key(profile_id)
    registry = profiles.read_registry()
    entry = registry["entries"].get(profile_id, {})
    instance = registry["instances"].get(key.instance_id, {})
    evidence = instance.get("validation_record", {})
    dist = next(
        (x for x in manifest.distributions if x.id == evidence.get("distribution_id")), None
    )
    release = (
        next((x for x in dist.releases if x.key == instance.get("artifact_key_if_managed")), None)
        if dist is not None
        else None
    )
    if release is None or release.qualification.native is None:
        _fail()
    version = evidence.get("catalog_version")
    if type(version) is not int or not 1 <= version <= manifest.version:
        _fail()
    primary = next(x for x in release.artifacts if x.kind == "primary")
    if (
        entry.get("kind") != "managed"
        or entry.get("active_instance_id") != key.instance_id
        or entry.get("approval_generation") != key.approval_generation
        or instance.get("kind") != "managed"
        or instance.get("owning_profile_uuid") != profile_id
        or instance.get("bundle_digest") != key.bundle_digest
        or instance.get("canonical_root") != key.canonical_root
        or instance.get("approved_relative_exe") != key.relative_executable
        or key.relative_executable != release.executable
        or evidence.get("source") != "owner_approved_managed"
        or evidence.get("source_revision") != release.source_revision
        or evidence.get("artifact_digest") != catalog.release_fingerprint(release, version)
        or evidence.get("content_digest") != catalog.release_content_fingerprint(release)
        or evidence.get("platform") != release.platform
        or evidence.get("architecture") != release.architecture
        or evidence.get("accelerator") != release.accelerator
        or evidence.get("device_families") != list(release.device_families)
        or evidence.get("reviewed_sequence") != release.reviewed_sequence
        or evidence.get("repository") != primary.repository.casefold()
        or instance.get("last_probe", {}).get("build") != release.qualification.native.build
    ):
        _fail()
    try:
        managed = profiles.managed_runtime_root().resolve(strict = True)
        expected = managed / "instances" / key.instance_id
        if (
            expected.parent != managed / "instances"
            or expected.resolve(strict = True) != expected
            or Path(key.canonical_root).resolve(strict = True) != expected
        ):
            _fail()
        executable = expected.joinpath(*release.executable.split("/"))
        if not executable.is_file() or executable.resolve(strict = True) != executable:
            _fail()
        if verify_bytes:
            runtime_archive.verify_reviewed_bundle(release, expected)
    except (OSError, ValueError, RuntimeError):
        _fail()
    host = require_host(release) if fresh_host else None
    device = host_evidence.matching_device(release, host) if host is not None else None
    if profiles.get_named_runtime_key(profile_id) != key:
        _fail()
    return QualifiedProfile(key, release, device, host)


def inspect_catalog_bound_runtime(key):
    """Prefer bounded reviewed hashing only for a large exact managed instance.

    No catalog bytes or digests are accepted from a caller. The registry and
    bundled catalog establish the current release before and after the fresh
    generic digest verification. Independent full catalog/host/launch guards
    are unchanged. Unsupported/small bundles use the existing serial path.
    """
    registry = profiles.read_registry()
    entry = registry["entries"].get(key.profile_id, {})
    if entry.get("kind") != "managed":
        return None
    instance = registry["instances"].get(key.instance_id, {})
    evidence = instance.get("validation_record", {})
    # The measured bottleneck is the many-file HIP package. Other
    # accelerators stay on the original serial path, even before reading the
    # large catalog. This hint confers no authority; require_profile below
    # still checks the exact reviewed release, owner and current key.
    if evidence.get("accelerator") != "hip":
        return None
    manifest = catalog.load_bundled_catalog()
    dist = next(
        (d for d in manifest.distributions if d.id == evidence.get("distribution_id")), None
    )
    release = (
        next((r for r in dist.releases if r.key == instance.get("artifact_key_if_managed")), None)
        if dist
        else None
    )
    if release is None or release.qualification.native is None:
        return None
    reviewed = {f.path: (f.size_bytes, f.sha256) for a in release.artifacts for f in a.files}
    if not profiles._reviewed_parallel_eligible(reviewed, release.executable):
        return None
    selected = require_profile(
        key.profile_id, manifest = manifest, verify_bytes = False, fresh_host = False
    )
    if selected.key != key or selected.release != release:
        _fail("Selected managed runtime qualification changed")
    candidate = profiles.inspect_reviewed_managed_bundle(key.canonical_root, reviewed)
    current = require_profile(key.profile_id, verify_bytes = False, fresh_host = False)
    if current != selected:
        _fail("Selected managed runtime qualification changed")
    return candidate


def _file_identity(path):
    try:
        raw = Path(path)
        if not raw.is_absolute() or str(raw).startswith(("\\\\", "//")):
            _fail("Model file must be local and absolute")
        actual = raw.resolve(strict = True)
        if str(actual).startswith(("\\\\", "//")):
            _fail("Model file must be local")
        before = actual.stat()
        if not stat.S_ISREG(before.st_mode):
            _fail("Model file is not regular")
        with actual.open("rb") as f:
            opened = os.fstat(f.fileno())
            sha = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(chunk)
            digest = sha.hexdigest()
            after = os.fstat(f.fileno())

        def identity(x):
            return (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns)

        final = actual.stat()
        # Windows Python path stat and handle fstat expose different creation/
        # change timestamps. Compare ctime only within the same observation kind.
        if (
            not identity(before) == identity(opened) == identity(after) == identity(final)
            or before.st_ctime_ns != final.st_ctime_ns
            or opened.st_ctime_ns != after.st_ctime_ns
            or raw.resolve(strict = True) != actual
        ):
            _fail("Model file changed during verification")
        return actual, before.st_size, digest
    except (OSError, TypeError, ValueError):
        _fail("Model file is unavailable")


def verify_blob(path, blob):
    actual, size, digest = _file_identity(path)
    if (size, digest) != (blob.size_bytes, blob.sha256):
        _fail("Model or projector bytes are not qualified for this runtime")
    return actual


def find_model(release, path):
    native = release.qualification.native
    if native is None:
        _fail()
    _, size, digest = _file_identity(path)
    models = [x for x in native.models if (x.model.size_bytes, x.model.sha256) == (size, digest)]
    if len(models) != 1:
        _fail("Model bytes are not qualified for this runtime")
    return models[0]


def _ordinal(release, device = None):
    if device is not None:
        if device not in release.qualification.native.devices:
            _fail()
        return device.ordinal
    values = {d.ordinal for d in release.qualification.native.devices}
    if len(values) != 1:
        _fail("Runtime ordinal qualification is ambiguous")
    return next(iter(values))


def require_model(
    release,
    intent,
    device = None,
):
    model = find_model(release, intent.gguf_path)
    if not getattr(intent, "disable_vision", False):
        path = getattr(intent, "mmproj_path", None)
        if model.projector is not None:
            if path is None:
                _fail("Qualified vision requires the exact reviewed projector")
            verify_blob(path, model.projector)
        elif path is not None:
            _fail("Unqualified projector")
    if (
        type(intent.n_ctx) is not int
        or not 0 < intent.n_ctx <= model.max_context
        or intent.n_parallel != model.parallel
        or intent.gpu_layers != model.gpu_layers
        or intent.tensor_split
        or intent.extra_args
        or intent.speculative_type not in (None, "none", "off")
        or getattr(intent, "cpu_fallback", False)
        or getattr(intent, "tensor_parallel", False)
        or getattr(intent, "n_cpu_moe", 0)
        or any(
            getattr(intent, k, None)
            for k in (
                "mtp_draft_path",
                "dspark_draft_path",
                "dflash_draft_path",
                "gguf_lora_path",
                "engram_precision",
                "audio_codec_path",
            )
        )
    ):
        _fail(
            f"Qualified model requires context <= {model.max_context}, {model.parallel} slot(s), {model.gpu_layers} GPU layers, and no speculative/extra launch overrides"
        )
    if intent.gpu_ids:
        # Physical HIP ordinal mapping is deliberately not part of the shared
        # placement contract. HIP is verified single-device Auto only.
        if (
            release.accelerator != "vulkan"
            or tuple(intent.gpu_ids) != (_ordinal(release, device),)
            or intent.expected_gpu_index_kind != "vulkan"
            or intent.gpu_ids_are_vulkan_ordinals is not True
        ):
            _fail(
                "Qualified runtime requires automatic device selection or its verified Vulkan ordinal"
            )
    return model


_DENIED_ENV = {
    "LLAMA_ARG_MODEL",
    "LLAMA_ARG_MODEL_URL",
    "LLAMA_ARG_HF_REPO",
    "LLAMA_ARG_HF_FILE",
    "LLAMA_ARG_MMPROJ",
    "LLAMA_ARG_MMPROJ_URL",
    "LLAMA_ARG_MMPROJ_AUTO",
    "LLAMA_ARG_DEVICE",
    "LLAMA_ARG_N_GPU_LAYERS",
    "LLAMA_ARG_GPU_LAYERS",
    "LLAMA_ARG_NO_MMPROJ_OFFLOAD",
    "LLAMA_ARG_MMPROJ_OFFLOAD",
    "MTMD_BACKEND_DEVICE",
    "LLAMA_ARG_CTX_SIZE",
    "LLAMA_ARG_N_PARALLEL",
}
_DENIED_FLAGS = {
    "--model-url",
    "-mu",
    "--hf-repo",
    "-hf",
    "--hf-file",
    "-hff",
    "--mmproj-url",
    "-mmu",
    "--mmproj-auto",
    "--no-mmproj-offload",
}


def _reject_remote_backend(argv, env):
    """The hardware proof is for one local device, never an RPC backend.

    llama-server registers RPC devices before interpreting --device, so appending
    the verified native ordinal does not neutralize an inherited RPC endpoint.
    Reject the complete override family before any qualified probe/prepare and
    again on the final effective launch. Stock never calls this guard.
    """
    for name, value in env.items():
        key = name.upper()
        if str(value).strip() and (
            key in {"LLAMA_ARG_RPC", "GGML_RPC"} or key.startswith(("LLAMA_ARG_RPC_", "GGML_RPC_"))
        ):
            _fail("Remote RPC backends are not qualified for this local runtime")
    for token in argv[1:]:
        flag = token.partition("=")[0].casefold()
        if flag in {"--rpc", "-rpc"} or flag.startswith("--rpc-"):
            _fail("Remote RPC backends are not qualified for this local runtime")


_TENSOR_PLACEMENT_ENV = {
    "LLAMA_ARG_OVERRIDE_TENSOR",
    "LLAMA_ARG_OVERRIDE_TENSOR_DRAFT",
    "LLAMA_ARG_SPEC_DRAFT_OVERRIDE_TENSOR",
    "LLAMA_ARG_CPU_MOE",
    "LLAMA_ARG_N_CPU_MOE",
    "LLAMA_ARG_N_CPU_FFN",
    "LLAMA_ARG_CPU_MOE_DRAFT",
    "LLAMA_ARG_N_CPU_MOE_DRAFT",
    "LLAMA_ARG_SPEC_DRAFT_CPU_MOE",
    "LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE",
    "LLAMA_ARG_TENSOR_SPLIT",
    "LLAMA_ARG_SPLIT_MODE",
    "LLAMA_ARG_MAIN_GPU",
}
_TENSOR_PLACEMENT_FLAGS = {
    "-ot",
    "--override-tensor",
    "-otd",
    "--override-tensor-draft",
    "--spec-draft-override-tensor",
    "-cmoe",
    "--cpu-moe",
    "-ncmoe",
    "--n-cpu-moe",
    "-ncffn",
    "--n-cpu-ffn",
    "-cmoed",
    "--cpu-moe-draft",
    "--spec-draft-cpu-moe",
    "-ncmoed",
    "--n-cpu-moe-draft",
    "--spec-draft-n-cpu-moe",
    "--spec-draft-ncmoe",
    "-ts",
    "--tensor-split",
}


def _external_kernel_path(name):
    key = name.upper()
    return key.startswith(("ROCBLAS_", "HIPBLASLT_", "HIPBLAS_", "TENSILE_")) and "PATH" in key


def _reject_unqualified_kernel_or_placement(
    argv,
    env,
    *,
    check_kernel = True,
):
    """The approved local package owns GPU kernels and tensor placement.

    BLAS/Tensile library-path overrides can load unreviewed kernel data outside
    the checked archive. Explicit tensor/CPU buffer overrides can defeat the
    verified layer count. Both are outside every current managed claim. The
    qualified HIP package ships its own reviewed kernels, so no external path
    is needed. Stock never calls this guard.
    """
    for name, value in env.items():
        key = name.upper()
        # An empty path variable can still change native getenv semantics.
        if check_kernel and _external_kernel_path(name):
            _fail("External BLAS or Tensile kernel path is not qualified for this runtime")
        if not str(value).strip():
            continue
        if key in _TENSOR_PLACEMENT_ENV:
            _fail("Inherited tensor placement override is not qualified for this runtime")
    if any(token.partition("=")[0].casefold() in _TENSOR_PLACEMENT_FLAGS for token in argv[1:]):
        _fail("Effective tensor placement override is not qualified for this runtime")
    # A single verified device may use the default layer or no split, and its
    # local selected list has only index zero. Do not admit row/tensor splitting
    # or an alternate main GPU even if a later planner emits those directly.
    modes = _values(argv, {"-sm", "--split-mode"})
    if modes not in ([], ["none"], ["layer"]):
        _fail("Effective tensor split mode is not qualified for this runtime")
    main = _values(argv, {"-mg", "--main-gpu"})
    if main not in ([], ["0"]):
        _fail("Effective main GPU selection is not qualified for this runtime")


def _values(argv, aliases):
    result = []
    args = iter(argv[1:])
    for token in args:
        flag, equals, value = token.partition("=")
        if flag in aliases:
            arg = value if equals else next(args, None)
            if not arg or arg.startswith("--"):
                _fail("Qualified runtime effective launch arguments are invalid")
            result.append(arg)
    return result


def _one(argv, aliases):
    values = _values(argv, aliases)
    if len(values) != 1:
        _fail("Qualified runtime effective launch arguments are invalid")
    return values[0]


def require_spawn(
    release,
    model,
    intent,
    argv,
    env,
    device = None,
):
    """Verify actual post-placement argv and environment before every managed Popen."""
    _reject_remote_backend(argv, env)
    _reject_unqualified_kernel_or_placement(argv, env)
    if any(str(value).strip() and key.upper() in _DENIED_ENV for key, value in env.items()):
        _fail("Inherited model, device or projector override is not qualified")
    if any(token.partition("=")[0] in _DENIED_FLAGS for token in argv[1:]):
        _fail("Effective runtime override is not qualified")
    verify_blob(_one(argv, {"-m", "--model"}), model.model)
    if _one(argv, {"-ngl", "--gpu-layers", "--n-gpu-layers"}) != str(model.gpu_layers):
        _fail("Effective GPU layer count is not qualified")
    context = _one(argv, {"-c", "--ctx-size"})
    parallel = _one(argv, {"-np", "--parallel"})
    if (
        not context.isascii()
        or not context.isdigit()
        or not 0 < int(context) <= model.max_context
        or parallel != str(model.parallel)
    ):
        _fail("Effective context or slot count is not qualified")
    prefix = {"vulkan": "Vulkan", "hip": "ROCm"}.get(release.accelerator)
    expected = prefix + str(_ordinal(release, device)) if prefix else None
    if expected is None or _one(argv, {"--device", "-dev"}) != expected:
        _fail("Effective runtime device is not qualified")
    projector_devices = _values(argv, {"--mmproj-device", "-mmdev"})
    if projector_devices and projector_devices != [expected]:
        _fail("Effective projector device is not qualified")
    projector = _values(argv, {"-mm", "--mmproj"})
    if model.projector is not None and not getattr(intent, "disable_vision", False):
        if len(projector) != 1 or "--no-mmproj" in argv:
            _fail("Effective projector is not qualified")
        verify_blob(projector[0], model.projector)
    elif projector or "--no-mmproj-auto" not in argv:
        _fail("Effective text-only launch could discover an unreviewed projector")


def restrict_loader_environment(runtime, release, base):
    """Use only the approved native directory and signed Windows system loader.

    A qualified named runtime may not inherit stock or SDK-native library paths.
    Keep app/credential/cache settings untouched; final argv/env guard rejects
    model overrides independently. Stock never calls this function.
    """
    from utils.prebuilt.runtime_windows_host import _system_directory, has_visibility_override

    if release.platform != "windows" or release.accelerator not in ("vulkan", "hip"):
        _fail()
    _reject_remote_backend((), base)
    # Stock's generic Windows builder may supply SDK kernel paths for other
    # builds. Qualified packages must resolve only their own reviewed data;
    # strip path overrides in the child copy, then reject any late reintroduction.
    _reject_unqualified_kernel_or_placement((), base, check_kernel = False)
    if has_visibility_override(
        {
            k: v
            for k, v in base.items()
            if not (
                k.upper() == "VK_LOADER_LAYERS_DISABLE"
                and v == "~implicit~"
                and release.accelerator == "vulkan"
            )
        }
    ):
        _fail("Unqualified native device visibility or backend override")
    selected = Path(runtime.library_dir).resolve(strict = True)
    system = _system_directory()
    remove = {
        "PATH",
        "HIP_PATH",
        "ROCM_PATH",
        "CUDA_PATH",
        "ONEAPI_ROOT",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "GGML_BACKEND_PATH",
        "GGML_BACKEND_DL",
        "VK_LOADER_LAYERS_DISABLE",
    }
    env = {
        k: v for k, v in base.items() if k.upper() not in remove and not _external_kernel_path(k)
    }
    env["PATH"] = str(selected) + os.pathsep + str(system)
    if release.accelerator == "vulkan":
        env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
    return env


def prepare_managed_spawn(runtime, release, device, argv, env):
    """Explicitly bind the one independently verified native ordinal for Auto."""
    _reject_remote_backend(argv, env)
    _reject_unqualified_kernel_or_placement(argv, env, check_kernel = False)
    if device is None:
        _fail("Exact runtime device is unavailable")
    prefix = {"vulkan": "Vulkan", "hip": "ROCm"}.get(release.accelerator)
    if prefix is None:
        _fail()
    if not _values(argv, {"-dev", "--device"}):
        argv = [*argv, "--device", prefix + str(device.ordinal)]
    return argv, restrict_loader_environment(runtime, release, env)


def managed_release_for_runtime(runtime):
    """Managed selected probes must use the same restricted native loader.

    Local profile inspection remains the pre-existing owner-approved probe
    path, not a managed model execution claim.
    """
    key = getattr(getattr(runtime, "key", None), "approved_key", None)
    if key is None:
        return None
    entry = profiles.read_registry()["entries"].get(key.profile_id, {})
    if entry.get("kind") != "managed":
        return None
    selected = require_profile(key.profile_id, verify_bytes = False, fresh_host = False)
    if selected.key != key:
        _fail()
    return selected.release


def qualified_cached_profile_ids(
    repo,
    filename,
    size,
    cache_path,
    *,
    manifest = None,
):
    """Informational registered compatibility for an exact completed Hub cache.

    This verifies the published model/companion bytes and current approved
    registry metadata. It does not probe GPUs, execute binaries or auto-select
    a profile; actual launch independently rechecks full bundle and fresh host.
    """
    if not isinstance(cache_path, str) or not cache_path:
        return []
    manifest = catalog.load_bundled_catalog() if manifest is None else manifest
    try:
        root = Path(cache_path)
        if (
            not root.is_absolute()
            or root.name.casefold() != ("models--" + repo.replace("/", "--")).casefold()
        ):
            return []
        verified = {}
        matches = set()
        statuses = dict(host_evidence.catalog_context(manifest, fresh = False).statuses)
        for distribution in manifest.distributions:
            for release in distribution.releases:
                native = release.qualification.native
                if native is None or statuses.get(release.key) == "unavailable":
                    continue
                for model in native.models:
                    if (model.repo.casefold(), model.model.filename, model.model.size_bytes) != (
                        repo.casefold(),
                        filename,
                        size,
                    ):
                        continue
                    identity = (model.revision, model.model, model.projector)
                    if identity not in verified:
                        try:
                            snapshot = root / "snapshots" / model.revision
                            verify_blob(snapshot / model.model.filename, model.model)
                            if model.projector is not None:
                                verify_blob(snapshot / model.projector.filename, model.projector)
                            verified[identity] = True
                        except (RuntimeError, ValueError, OSError):
                            verified[identity] = False
                    if verified[identity]:
                        matches.add(release.key)
        if not matches:
            return []
        result = []
        for profile_id, entry in profiles.read_registry()["entries"].items():
            if entry.get("kind") != "managed":
                continue
            try:
                selected = require_profile(
                    profile_id, manifest = manifest, verify_bytes = False, fresh_host = False
                )
            except (RuntimeError, ValueError, OSError):
                continue
            if selected.release.key in matches:
                result.append(profile_id)
        return sorted(result)
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
        return []
