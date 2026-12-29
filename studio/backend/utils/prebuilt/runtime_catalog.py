# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bundled, reviewed runtime catalog. Parsing has no network or executable side effects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.resources import files
import json
import re
from urllib.parse import quote, urlsplit


_MAX_CATALOG_BYTES = 1024 * 1024
_MAX_ARTIFACT_BYTES = 16 * 1024**3
_MAX_RELEASE_BYTES = 32 * 1024**3
_REDIRECT_HOSTS = frozenset(
    {"release-assets.githubusercontent.com", "objects.githubusercontent.com"}
)
_PLATFORMS = frozenset({"windows", "linux", "darwin"})
_ARCHITECTURES = frozenset({"x64", "arm64", "x86"})
_ACCELERATORS = frozenset({"cpu", "vulkan", "hip", "cuda", "metal", "sycl", "opencl"})
_SLUG = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,123}\.zip")
_RESERVED_WIN = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", re.I)


@dataclass(frozen = True)
class ArchiveFile:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen = True)
class Artifact:
    kind: str
    repository: str
    asset_id: str
    filename: str
    url: str
    redirect_hosts: tuple[str, ...]
    size_bytes: int
    sha256: str
    archive_prefix: str
    expanded_size_bytes: int
    files: tuple[ArchiveFile, ...]
    provenance: str


@dataclass(frozen = True)
class NativeDependency:
    filename: str
    version: str
    sha256: str
    signer: str


@dataclass(frozen = True)
class NativeDevice:
    vendor_id: str
    device_id: str
    family: str
    backend_driver: str
    ordinal: int
    description: str
    dependencies: tuple[NativeDependency, ...]


@dataclass(frozen = True)
class ModelBlob:
    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen = True)
class QualifiedModel:
    repo: str
    revision: str
    format: str
    graph: str
    model: ModelBlob
    projector: ModelBlob | None
    max_context: int
    parallel: int
    gpu_layers: int


@dataclass(frozen = True)
class NativeQualification:
    build: int
    devices: tuple[NativeDevice, ...]
    models: tuple[QualifiedModel, ...]


@dataclass(frozen = True)
class Qualification:
    evidence: str
    protocol_verified: bool
    driver: str
    formats: tuple[str, ...]
    graphs: tuple[str, ...]
    # Legacy fixtures are parseable but cannot become structured launch authority.
    native: NativeQualification | None = None


@dataclass(frozen = True)
class Release:
    key: str
    source_revision: str
    tag: str
    reviewed_sequence: int
    platform: str
    architecture: str
    accelerator: str
    device_families: tuple[str, ...]
    executable: str
    qualification: Qualification
    artifacts: tuple[Artifact, ...]


@dataclass(frozen = True)
class Distribution:
    id: str
    name: str
    publisher: str
    homepage: str
    license: str
    format_notes: tuple[str, ...]
    source_note: str
    releases: tuple[Release, ...]


@dataclass(frozen = True)
class Catalog:
    version: int
    distributions: tuple[Distribution, ...]


def _fail():
    raise ValueError("Invalid runtime catalog")


def _fields(value, names):
    if type(value) is not dict or set(value) != set(names.split()):
        _fail()


def _text(
    value,
    *,
    max_len = 1024,
    empty = False,
):
    if (
        type(value) is not str
        or len(value) > max_len
        or (not value and not empty)
        or value != value.strip()
        or (value and not value.isprintable())
    ):
        _fail()
    return value


def _integer(value, *, maximum = None):
    if type(value) is not int or value < 1 or (maximum is not None and value > maximum):
        _fail()
    return value


def _slug(value):
    if not _SLUG.fullmatch(_text(value, max_len = 128)):
        _fail()
    return value


def _items(values):
    if type(values) is not list:
        _fail()
    return values


def _strings(values, *, nonempty = False):
    result = tuple(_text(value) for value in _items(values))
    if (nonempty and not result) or len(set(result)) != len(result):
        _fail()
    return result


def _https_url(value):
    value = _text(value, max_len = 2048)
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.netloc != parsed.hostname:
        _fail()
    if parsed.query or parsed.fragment:
        _fail()
    return value


def _safe_relative(value, *, empty = False):
    value = _text(value, max_len = 240, empty = empty)
    if empty and not value:
        return value
    if "\\" in value or ":" in value:
        _fail()
    if any(
        not part
        or part in (".", "..")
        or part.endswith((".", " "))
        or part.startswith(" ")
        or not part.isascii()
        or not re.fullmatch(r"[A-Za-z0-9._+ ()-]+", part)
        or _RESERVED_WIN.match(part)
        or any(char in part for char in '<>"|?*')
        for part in value.split("/")
    ):
        _fail()
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail()
        result[key] = value
    return result


def _nonfinite(_value):
    _fail()


_MAX_ARCHIVE_FILES = 4096
_SCRIPT_SUFFIXES = (
    ".bat",
    ".cmd",
    ".ps1",
    ".sh",
    ".py",
    ".js",
    ".vbs",
    ".msi",
    ".com",
    ".scr",
    ".lnk",
    ".reg",
)


def _archive_file(value):
    _fields(value, "path size_bytes sha256")
    path = _safe_relative(value["path"])
    size = value["size_bytes"]
    digest = _text(value["sha256"], max_len = 64)
    if (
        path.lower().endswith(_SCRIPT_SUFFIXES)
        or type(size) is not int
        or not 0 <= size <= _MAX_ARTIFACT_BYTES
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        _fail()
    return ArchiveFile(path, size, digest)


def _validate_layout(files):
    # Register every path segment, not merely full filenames. A case-aliased
    # directory, duplicate file or prefix collision is invalid on every host.
    paths, directories = set(), {}
    if not 1 <= len(files) <= _MAX_ARCHIVE_FILES:
        _fail()
    for item in files:
        parts = item.path.split("/")
        for i in range(1, len(parts)):
            directory = "/".join(parts[:i])
            folded = directory.casefold()
            if folded in paths or directories.setdefault(folded, directory) != directory:
                _fail()
        key = item.path.casefold()
        if key in paths or key in directories:
            _fail()
        paths.add(key)


def _artifact(value, tag):
    _fields(
        value,
        "kind repository asset_id filename url redirect_hosts size_bytes sha256 "
        "archive_prefix expanded_size_bytes files provenance",
    )
    kind = value["kind"]
    if kind not in ("primary", "dependency"):
        _fail()
    repository = _text(value["repository"], max_len = 201)
    if not _REPOSITORY.fullmatch(repository):
        _fail()
    asset_id = _text(value["asset_id"], max_len = 20)
    if not re.fullmatch(r"[1-9][0-9]{0,19}", asset_id):
        _fail()
    filename = _text(value["filename"], max_len = 128)
    if not _FILENAME.fullmatch(filename) or _RESERVED_WIN.match(filename):
        _fail()
    url = _https_url(value["url"])
    expected = {
        f"https://github.com/{repository}/releases/download/"
        f"{quote(tag, safe = '')}/{quote(filename, safe = '')}",
        f"https://api.github.com/repos/{repository}/releases/assets/{asset_id}",
    }
    if url not in expected:
        _fail()
    redirects = _strings(value["redirect_hosts"])
    if not set(redirects).issubset(_REDIRECT_HOSTS):
        _fail()
    digest = _text(value["sha256"], max_len = 64)
    if not re.fullmatch("[0-9a-f]{64}", digest):
        _fail()
    files = tuple(_archive_file(item) for item in _items(value["files"]))
    _validate_layout(files)
    expanded = _integer(value["expanded_size_bytes"], maximum = _MAX_ARTIFACT_BYTES)
    if sum(item.size_bytes for item in files) != expanded:
        _fail()
    return Artifact(
        kind,
        repository,
        asset_id,
        filename,
        url,
        redirects,
        _integer(value["size_bytes"], maximum = _MAX_ARTIFACT_BYTES),
        digest,
        _safe_relative(value["archive_prefix"], empty = True),
        expanded,
        files,
        _text(value["provenance"]),
    )


def _hex(value, length):
    value = _text(value, max_len = length)
    if not re.fullmatch(r"[0-9a-f]{" + str(length) + "}", value):
        _fail()
    return value


def _dependency(value):
    _fields(value, "filename version sha256 signer")
    filename = _safe_relative(value["filename"])
    if "/" in filename or not filename.lower().endswith(".dll"):
        _fail()
    return NativeDependency(
        filename, _text(value["version"]), _hex(value["sha256"], 64), _text(value["signer"])
    )


def _native_device(value):
    _fields(value, "vendor_id device_id family backend_driver ordinal description dependencies")
    ordinal = value["ordinal"]
    if type(ordinal) is not int or not 0 <= ordinal < 256:
        _fail()
    dependencies = tuple(_dependency(item) for item in _items(value["dependencies"]))
    if len({item.filename.casefold() for item in dependencies}) != len(dependencies):
        _fail()
    return NativeDevice(
        _hex(value["vendor_id"], 4),
        _hex(value["device_id"], 4),
        _slug(value["family"]),
        _text(value["backend_driver"]),
        ordinal,
        _text(value["description"]),
        dependencies,
    )


def _model_blob(value):
    _fields(value, "filename size_bytes sha256")
    filename = _safe_relative(value["filename"])
    if "/" in filename or not filename.lower().endswith(".gguf"):
        _fail()
    return ModelBlob(
        filename, _integer(value["size_bytes"], maximum = 64 * 1024**3), _hex(value["sha256"], 64)
    )


def _qualified_model(value):
    _fields(value, "repo revision format graph model projector max_context parallel gpu_layers")
    repo = _text(value["repo"], max_len = 201)
    if not _REPOSITORY.fullmatch(repo):
        _fail()
    model = _model_blob(value["model"])
    projector = None if value["projector"] is None else _model_blob(value["projector"])
    if projector is not None and (
        projector.filename.casefold() == model.filename.casefold()
        or projector.sha256 == model.sha256
    ):
        _fail()
    return QualifiedModel(
        repo,
        _hex(value["revision"], 40),
        _text(value["format"]),
        _text(value["graph"]),
        model,
        projector,
        _integer(value["max_context"], maximum = 2**31 - 1),
        _integer(value["parallel"], maximum = 1024),
        _integer(value["gpu_layers"], maximum = 2**31 - 1),
    )


def _native_qualification(value, formats, graphs, families):
    _fields(value, "build devices models")
    devices = tuple(_native_device(item) for item in _items(value["devices"]))
    models = tuple(_qualified_model(item) for item in _items(value["models"]))
    if (
        not devices
        or not models
        or any(device.family not in families for device in devices)
        or len(
            {
                (
                    device.vendor_id,
                    device.device_id,
                    device.family,
                    device.backend_driver,
                    device.ordinal,
                )
                for device in devices
            }
        )
        != len(devices)
        or len({model.model.sha256 for model in models}) != len(models)
        or any(model.format not in formats or model.graph not in graphs for model in models)
    ):
        _fail()
    return NativeQualification(_integer(value["build"], maximum = 2**31 - 1), devices, models)


def _qualification(value, families):
    fields = "evidence protocol_verified driver formats graphs"
    if isinstance(value, dict) and "native" in value:
        fields += " native"
    _fields(value, fields)
    if value["protocol_verified"] is not True:
        _fail()
    formats = _strings(value["formats"], nonempty = True)
    graphs = _strings(value["graphs"], nonempty = True)
    native = (
        _native_qualification(value["native"], formats, graphs, families)
        if "native" in value
        else None
    )
    return Qualification(
        _text(value["evidence"]), True, _text(value["driver"]), formats, graphs, native
    )


def _release(value):
    _fields(
        value,
        "key source_revision tag reviewed_sequence platform architecture accelerator "
        "device_families executable qualification artifacts",
    )
    source = _text(value["source_revision"], max_len = 40)
    if not re.fullmatch("[0-9a-f]{40}", source):
        _fail()
    tag = _text(value["tag"], max_len = 128)
    platform = value["platform"]
    architecture = value["architecture"]
    accelerator = value["accelerator"]
    if (
        platform not in _PLATFORMS
        or architecture not in _ARCHITECTURES
        or accelerator not in _ACCELERATORS
    ):
        _fail()
    executable = _safe_relative(value["executable"])
    expected_executable = "llama-server.exe" if platform == "windows" else "llama-server"
    if executable.rsplit("/", 1)[-1] != expected_executable:
        _fail()
    artifacts = tuple(_artifact(item, tag) for item in _items(value["artifacts"]))
    if (
        sum(item.kind == "primary" for item in artifacts) != 1
        or len({item.filename.casefold() for item in artifacts}) != len(artifacts)
        or len({(item.repository, item.asset_id) for item in artifacts}) != len(artifacts)
        or sum(item.size_bytes for item in artifacts) > _MAX_RELEASE_BYTES
        or sum(item.expanded_size_bytes for item in artifacts) > _MAX_RELEASE_BYTES
    ):
        _fail()
    _validate_layout(tuple(file for artifact in artifacts for file in artifact.files))
    if not any(
        file.path == executable and file.size_bytes > 0
        for artifact in artifacts
        if artifact.kind == "primary"
        for file in artifact.files
    ):
        _fail()
    families = tuple(sorted(_strings(value["device_families"])))
    qualification = _qualification(value["qualification"], families)
    if qualification.native is not None and accelerator == "cpu":
        _fail()  # Structured v1 records describe a verified GPU execution mode.
    return Release(
        _slug(value["key"]),
        source,
        tag,
        _integer(value["reviewed_sequence"]),
        platform,
        architecture,
        accelerator,
        families,
        executable,
        qualification,
        artifacts,
    )


def _distribution(value):
    _fields(value, "id name publisher homepage license format_notes source_note releases")
    return Distribution(
        _slug(value["id"]),
        _text(value["name"], max_len = 128),
        _text(value["publisher"], max_len = 128),
        _https_url(value["homepage"]),
        _text(value["license"]),
        _strings(value["format_notes"]),
        _text(value["source_note"]),
        tuple(_release(item) for item in _items(value["releases"])),
    )


def _validate_catalog(catalog):
    seen_distributions = set()
    seen_keys = set()
    seen_releases = set()
    seen_sequences = set()
    seen_assets = {}
    for distribution in catalog.distributions:
        if distribution.id in seen_distributions:
            _fail()
        seen_distributions.add(distribution.id)
        for release in distribution.releases:
            variant = (
                distribution.id,
                release.platform,
                release.architecture,
                release.accelerator,
                release.device_families,
            )
            release_key = (variant, release.tag)
            sequence_key = (variant, release.reviewed_sequence)
            if (
                release.key in seen_keys
                or release_key in seen_releases
                or sequence_key in seen_sequences
            ):
                _fail()
            seen_keys.add(release.key)
            seen_releases.add(release_key)
            seen_sequences.add(sequence_key)
            for artifact in release.artifacts:
                asset_key = (artifact.repository.casefold(), artifact.asset_id)
                identity = (
                    artifact.filename,
                    artifact.sha256,
                    artifact.size_bytes,
                    artifact.archive_prefix,
                    artifact.expanded_size_bytes,
                    artifact.files,
                )
                if seen_assets.setdefault(asset_key, identity) != identity:
                    _fail()


def parse_catalog(text: str) -> Catalog:
    """Schema check, not an authenticity claim. Trust comes from the bundled resource."""
    try:
        if type(text) is not str or len(text.encode("utf-8")) > _MAX_CATALOG_BYTES:
            _fail()
        data = json.loads(text, object_pairs_hook = _pairs, parse_constant = _nonfinite)
        _fields(data, "schema version distributions")
        if type(data["schema"]) is not int or data["schema"] != 1:
            _fail()
        catalog = Catalog(
            _integer(data["version"]),
            tuple(_distribution(item) for item in _items(data["distributions"])),
        )
        _validate_catalog(catalog)
        return catalog
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, UnicodeError):
        raise ValueError("Invalid runtime catalog") from None


def load_bundled_catalog() -> Catalog:
    try:
        resource = files(__package__).joinpath("runtime_catalog.json")
        with resource.open("rb") as stream:
            data = stream.read(_MAX_CATALOG_BYTES + 1)
        if len(data) > _MAX_CATALOG_BYTES:
            _fail()
        return parse_catalog(data.decode("utf-8"))
    except (OSError, UnicodeError):
        raise ValueError("Runtime catalog unavailable") from None


def catalog_options(
    catalog: Catalog,
    *,
    platform: str,
    architecture: str,
    accelerators: set[str] | None,
    device_families: set[str] | None = None,
    release_host_status: dict[str, str] | None = None,
):
    """Informational entries never become installable; no default substitution."""
    result = []
    for distribution in catalog.distributions:
        metadata = {
            "distribution_id": distribution.id,
            "name": distribution.name,
            "publisher": distribution.publisher,
            "homepage": distribution.homepage,
            "license": distribution.license,
            "format_notes": list(distribution.format_notes),
        }
        if not distribution.releases:
            result.append(
                {**metadata, "status": "informational", "reason": distribution.source_note}
            )
            continue
        for release in distribution.releases:
            if (
                release.platform != platform
                or release.architecture != architecture
                or (accelerators is not None and release.accelerator not in accelerators)
                or (
                    device_families is not None
                    and release.device_families
                    and not set(release.device_families).intersection(device_families)
                )
            ):
                status, reason = "unavailable", "This release does not match the host"
            elif release.qualification.native is not None:
                # Never infer exact accelerator/device/driver qualification from
                # the Cartesian product of generic accelerator/family sets.
                status = (release_host_status or {}).get(release.key, "awaiting_device_validation")
                if status not in {"eligible", "unavailable", "awaiting_device_validation"}:
                    _fail()
                reason = {
                    "eligible": "Reviewed package; local validation is still required",
                    "unavailable": "This release does not match the verified host",
                    "awaiting_device_validation": "Exact device and driver compatibility needs validation",
                }[status]
            elif accelerators is None or (release.device_families and device_families is None):
                status = "awaiting_device_validation"
                reason = "Device compatibility needs validation"
            else:
                status, reason = "eligible", "Reviewed package; local validation is still required"
            result.append(
                {
                    **metadata,
                    "release_key": release.key,
                    "tag": release.tag,
                    "platform": release.platform,
                    "architecture": release.architecture,
                    "accelerator": release.accelerator,
                    "status": status,
                    "reason": reason,
                    "download_bytes": sum(item.size_bytes for item in release.artifacts),
                    "expanded_bytes": sum(item.expanded_size_bytes for item in release.artifacts),
                }
            )
    return result


def release_fingerprint(release: Release, catalog_version: int) -> str:
    """Bind a reservation to the exact reviewed catalog version and artifact set."""
    if not isinstance(release, Release) or type(catalog_version) is not int or catalog_version < 1:
        _fail()
    fields = asdict(release)
    if fields["qualification"]["native"] is None:
        del fields["qualification"]["native"]
    text = json.dumps(
        {"version": catalog_version, "release": fields},
        sort_keys = True,
        separators = (",", ":"),
        ensure_ascii = True,
        allow_nan = False,
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def release_content_fingerprint(release: Release) -> str:
    """Immutable release bytes/layout identity across reviewed catalog versions."""
    fields = asdict(release)
    fields.pop("qualification")
    normalized = []
    for artifact in fields["artifacts"]:
        artifact = dict(artifact)
        for key in ("provenance", "url", "redirect_hosts"):
            artifact.pop(key)
        artifact["repository"] = artifact["repository"].casefold()
        artifact["files"] = sorted(artifact["files"], key = lambda item: item["path"])
        normalized.append(artifact)
    fields["artifacts"] = sorted(
        normalized, key = lambda item: (item["repository"], item["asset_id"])
    )
    text = json.dumps(
        fields, sort_keys = True, separators = (",", ":"), ensure_ascii = True, allow_nan = False
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()
