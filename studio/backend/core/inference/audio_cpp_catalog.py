# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

from core.inference import audio_cpp_models as acm
from core.inference import audio_cpp_spec_packages as spec_packages
from core.inference.audio_cpp_models import AUDIO_CPP_REPO, AudioCppHeader, RepoFile
from core.inference.audio_workflows import AUDIO_WORKFLOW_IDS
from hub.utils.state_dir import state_root
from loggers import get_logger
from models.inference import AudioCatalogModel, AudioCatalogResponse
from utils.scan_memo import in_scan_memo
from utils.utils import hf_env_offline

logger = get_logger(__name__)

_SAVED_NAME = "audio_cpp_catalog.json"
_MAX_SAVED_BYTES = 2 << 20
_MAX_PROBES = 24
_MAX_COMMUNITY_PROBES = 96
_WORKERS = 8
_DEADLINE_SECONDS = 10.0
_LIVE_TTL_SECONDS = 300.0
# For a repo the Hub's audio.cpp list does not name: a download reads its files again anyway.
_UNNAMED_REPO_KEEP_SECONDS = 3600.0
# A saved or cache-only answer is retried sooner, but not on every call of an offline host.
_DEGRADED_TTL_SECONDS = 30.0
_FAMILY_RE = re.compile(r"^[a-z0-9_]+$")
_STATUSES = frozenset(("supported", "community", "experimental", "testing", "wip"))
_TASKS = frozenset(("tts", "music", "asr", "sep"))
_NO_FAMILY = "Unsloth Studio could not tell which model family this is."
_NO_PAGE = "Unsloth Studio has no Audio page for this model yet."

_cache_lock = threading.Lock()
_build_lock = threading.Lock()
_cache: dict[tuple, tuple[float, float, AudioCatalogResponse]] = {}
_commits: list[tuple[float, dict[str, str]]] = []


def forget_audio_catalog() -> None:
    with _cache_lock:
        _cache.clear()
        _commits.clear()


def audio_catalog_payload(*, network: bool = True) -> AudioCatalogResponse:
    """Unfiltered rows: the route filters per account. Never raises for Hub/IO."""
    specs_dir = _model_specs_dir()
    try:
        key = (bool(network), str(specs_dir), specs_dir.stat().st_mtime if specs_dir else None)
    except OSError:
        key = (bool(network), None, None)
    # One build at a time: concurrent cold callers wait rather than each listing the Hub.
    with _build_lock:
        with _cache_lock:
            hit = _cache.get(key)
        if hit is not None and time.monotonic() - hit[0] < hit[1]:
            payload = hit[2]
        else:
            payload, complete = _build(network, specs_dir)
            live = payload.source == "hub" and complete
            ttl = _LIVE_TTL_SECONDS if live else _DEGRADED_TTL_SECONDS
            with _cache_lock:
                _cache[key] = (time.monotonic(), ttl, payload)
    # Downloads change faster than the listing, so they are marked outside its cache.
    rows = [*payload.models, *_unlisted_downloads({m.id.lower() for m in payload.models})]
    return payload.model_copy(update = {"models": mark_downloaded(rows)})


def _unlisted_downloads(listed: set[str]) -> list[AudioCatalogModel]:
    try:
        here = [m for m in acm.downloaded_models() if m.id.lower() not in listed and m.tools]
        return [model_row(m.id, m) for m in here]
    except Exception as exc:  # noqa: BLE001 - the listing stands without them
        logger.debug("audio.cpp catalog: downloaded models unreadable: %s", exc)
        return []


def mark_downloaded(models: Sequence[AudioCatalogModel]) -> list[AudioCatalogModel]:
    from core.inference.audio_cpp_files import downloaded_tools

    try:
        held = {m.id.lower(): downloaded_tools(m) for m in acm.downloaded_models()}
    except Exception as exc:  # noqa: BLE001 - an unreadable cache marks nothing downloaded
        logger.debug("audio.cpp catalog: downloaded models unreadable: %s", exc)
        held = {}
    out = []
    for row in models:
        ours = {t: v for t, v in held.get(row.id.lower(), {}).items() if t in row.tools}
        update = {"downloaded": row.id.lower() in held, "downloaded_tools": list(ours)}
        out.append(row.model_copy(update = {**update, "tools": {**row.tools, **ours}}))
    return out


def community_repos() -> list[str]:
    return list(_spec_targets(acm.runtime_specs(), ())[1])


def _model_specs_dir() -> Optional[Path]:
    try:
        from core.inference.audio_cpp_server import find_audio_cpp_server_binary

        binary = find_audio_cpp_server_binary()
        parents = list(Path(binary).resolve().parents)[:3] if binary else []
        return next((p / "model_specs" for p in parents if (p / "model_specs").is_dir()), None)
    except Exception:  # noqa: BLE001 - no runtime, no specs
        return None


def _spec_targets(index: dict[str, dict], folders: Sequence[str]) -> tuple[dict, dict]:
    by_lower = {f.lower(): f for f in folders}
    umbrella: dict[str, str] = {}
    community: dict[str, tuple[str, Counter]] = {}
    for family, spec in index.items():
        for package in spec_packages.spec_packages(spec):
            repo = package.repo
            if not repo or repo.lower() == AUDIO_CPP_REPO.lower():
                where = package.target_directory or package.files[0]
                folder = by_lower.get(where.strip("/").split("/")[0].lower())
                if folder:
                    umbrella.setdefault(folder, family)
            elif acm._REPO_ID_RE.match(repo):
                community.setdefault(repo.lower(), (repo, Counter()))[1][family] += 1
    return umbrella, {repo: [f for f, _n in c.most_common()] for repo, c in community.values()}


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _saved_path(create: bool = False) -> Optional[Path]:
    root = state_root(create = create)
    return root / _SAVED_NAME if root is not None else None


def _read_saved() -> dict:
    try:
        path = _saved_path()
        if path is None or path.stat().st_size > _MAX_SAVED_BYTES:
            return {}
        data = json.loads(path.read_text(encoding = "utf-8"))
        folders = {}
        for name, entry in data["folders"].items():
            files = [RepoFile(str(rel), int(size)) for rel, size in entry["files"]]
            # Only repo paths under their own folder: a damaged file must not point at the host.
            if not re.fullmatch(r"[\w.\-]+", name) or name in (".", ".."):
                continue
            files = [f for f in files if f.path.startswith(f"{name}/") and ".." not in f.path]
            family = entry.get("family")
            folders[name] = (files, family if isinstance(family, str) else None, entry.get("spec"))
        if data.get("schema") != 1:
            return {}
        return {"fetched_at": float(data["fetched_at"]), "folders": folders}
    except Exception:  # noqa: BLE001 - missing, damaged or foreign: no saved listing
        return {}


def saved_files(folder: str) -> list[RepoFile]:
    try:
        path = _saved_path()
        folders = _saved_folders(path, path.stat().st_mtime_ns) if path is not None else {}
    except OSError:
        return []
    return list(folders.get(folder.lower(), ()))


@functools.lru_cache(maxsize = 1)
def _saved_folders(_path: Path, _mtime_ns: int) -> dict[str, list[RepoFile]]:
    return {name.lower(): e[0] for name, e in _read_saved().get("folders", {}).items()}


def _write_saved(fetched_at: float, folders: dict, found: dict) -> None:
    def dump(with_specs: bool) -> bytes:
        rows = {
            name: {
                "files": [[f.path, f.size] for f in files],
                "family": found.get(name, (None, None))[0],
                "spec": found.get(name, (None, None))[1] if with_specs else None,
            }
            for name, files in folders.items()
        }
        data = {"schema": 1, "fetched_at": fetched_at, "folders": rows}
        return json.dumps(data, separators = (",", ":")).encode("utf-8")

    text = dump(True)
    if len(text) > _MAX_SAVED_BYTES:
        text = dump(False)
    path = _saved_path(create = True)
    if path is None or len(text) > _MAX_SAVED_BYTES:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(text)
        os.replace(tmp, path)
    except OSError as exc:
        logger.debug("audio.cpp catalog: could not save the listing: %s", exc)
        try:
            tmp.unlink(missing_ok = True)
        except OSError:
            pass


def _group(files: Sequence[RepoFile]) -> dict[str, list[RepoFile]]:
    out: dict[str, list[RepoFile]] = {}
    for f in files:
        head, sep, _rest = f.path.partition("/")
        if sep and not acm._SKIP_FILE_RE.search(f.path):
            out.setdefault(head, []).append(f)
    return {k: v for k, v in out.items() if any(f.path.lower().endswith(".gguf") for f in v)}


def _bounded(jobs: dict[Any, Callable[[], Any]]) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    if not jobs:
        return out
    pool = ThreadPoolExecutor(max_workers = _WORKERS, thread_name_prefix = "audio-catalog")
    try:
        futures = {pool.submit(job): name for name, job in jobs.items()}
        done, _late = wait(futures, timeout = _DEADLINE_SECONDS)
        for future in done:
            try:
                out[futures[future]] = future.result()
            except Exception as exc:  # noqa: BLE001 - one unreadable repo never hides the rest
                logger.debug("audio.cpp catalog: %s: %s", futures[future], exc)
    finally:
        pool.shutdown(wait = False, cancel_futures = True)
    return out


def _text(value: Any, limit: int) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def catalog_row(
    model_id: str,
    family: Optional[str],
    spec: Optional[dict],
    files: Sequence[RepoFile],
    read: acm.HeaderReader,
    tags: Sequence[str] = (),
) -> AudioCatalogModel:
    ref = acm.parse_identifier(model_id)
    try:
        model = None
        if files and (family or not ref.folder):
            model = acm.build_model(ref, files, read, tags = tags)
        if model is not None:
            return model_row(model_id, model, spec)
        if not family:
            return _card(model_id, family, spec, unsupported_reason = _NO_FAMILY)
        policy = acm.family_policy(family, spec or None, (ref.folder, model_id), ref.display_name)
        return _card(
            model_id,
            family,
            spec,
            task = policy.task,
            separation_goal = policy.separation.goal if policy.separation is not None else None,
            unsupported_reason = policy.unsupported or (None if policy.tools else _NO_PAGE),
            tools = dict.fromkeys(policy.tools, ""),
            workflows = policy.workflows,
            sings = _sings([policy]),
        )
    except Exception as exc:  # noqa: BLE001 - a malformed spec refuses its row, not the list
        logger.debug("audio.cpp catalog: %s failed: %s", model_id, exc)
        reason = "Unsloth Studio could not read this model's spec."
        return _card(model_id, family, spec, unsupported_reason = reason)


def model_row(
    model_id: str,
    model: acm.AudioCppModel,
    spec: Optional[dict] = None,
) -> AudioCatalogModel:
    tools = model.tool_variants
    offered = [model.with_variant(v) for v in model.variants]
    running = [m for m in offered if not m.unsupported]
    families = {v.facts.get("family") for v in model.variants}
    return _card(
        model_id,
        model.family or None,
        spec if len(families) == 1 else None,
        task = model.task,
        separation_goal = model.separation.goal if model.separation is not None else None,
        unsupported_reason = model.unsupported or (None if tools else _NO_PAGE),
        tools = tools,
        workflows = {w for m in running for w in m.workflows},
        sings = _sings(running),
        size_bytes = model.size_bytes or None,
        smallest_size_bytes = min((m.size_bytes for m in offered if not m.cpu_only), default = 0)
        or None,
    )


def _sings(models: Sequence[Any]) -> Optional[bool]:
    modes = [m.music.modes for m in models if "music" in m.tools and m.music is not None]
    return any(mode.lyrics != "unused" for some in modes for mode in some) if modes else None


def _card(
    model_id: str,
    family: Optional[str],
    spec: Optional[dict],
    *,
    unsupported_reason: Optional[str],
    task: str = "",
    workflows: Collection[str] = (),
    tools: Mapping[str, str] = {},
    **facts: Any,
) -> AudioCatalogModel:
    ref = acm.parse_identifier(model_id)
    spec = _dict(spec)
    languages = spec.get("languages")
    if isinstance(languages, list):
        languages = [x for x in languages if isinstance(x, str) and x][:32] or None
    else:
        languages = None
    status = spec.get("status")
    return AudioCatalogModel(
        id = model_id,
        repo_id = str(ref.repo_id),
        folder = ref.folder,
        source = "umbrella" if ref.folder else "community",
        display_name = _text(spec.get("display_name"), 120) or ref.display_name,
        family = family,
        task = task if task in _TASKS else "",
        workflows = [] if unsupported_reason else [w for w in AUDIO_WORKFLOW_IDS if w in workflows],
        tools = {} if unsupported_reason else dict(tools),
        description = _text(spec.get("description"), 280),
        languages = None if languages == ["auto"] else languages,
        status = status if status in _STATUSES else None,
        unsupported_reason = unsupported_reason,
        **facts,
    )


@in_scan_memo
def _build(network: bool, specs_dir: Optional[Path]) -> tuple[AudioCatalogResponse, bool]:
    """Returns (catalog, whether every family probe answered)."""
    # The community half needs nothing from the umbrella half, so the two ask the Hub side by side.
    repos = community_repos()
    commits = _public_commits([AUDIO_CPP_REPO, *repos]) if network else None

    def listed(repo: str) -> tuple[list[RepoFile], bool, str]:
        if not network:
            return *acm.list_files(repo, "", False, network = False), ""
        # No answer at all: ask for each repo, so that a Hub that is away is noticed as before.
        keep = 0.0 if commits is None or repo == AUDIO_CPP_REPO else _UNNAMED_REPO_KEEP_SECONDS
        return acm.list_public_files(repo, (commits or {}).get(repo.lower(), ""), keep)

    with ThreadPoolExecutor(1, thread_name_prefix = "audio-catalog") as pool:
        others = pool.submit(_read_community, repos, listed, network)
        return _build_with(network, specs_dir, listed, others)


def _public_commits(repos: Sequence[str]) -> Optional[dict[str, str]]:
    """What each public audio.cpp repo is at now, in one request; None if the Hub was not asked."""
    if hf_env_offline() or not any(acm._saved_listing(repo) for repo in repos):
        return None
    if _commits and time.monotonic() - _commits[0][0] < _LIVE_TTL_SECONDS:
        return _commits[0][1]
    from huggingface_hub import HfApi

    try:
        listed = HfApi(token = False).list_models(
            filter = "audio.cpp", sort = "downloads", limit = 100, expand = ["sha"]
        )
        commits = {info.id.lower(): info.sha for info in listed if info.sha}
    except Exception as exc:  # noqa: BLE001 - each repo is asked instead
        logger.debug("audio.cpp catalog: no list of commits: %s", exc)
        return None
    _commits[:] = [(time.monotonic(), commits)]
    return commits


@in_scan_memo
def _read_community(
    repos: Sequence[str], listed: Callable, network: bool
) -> tuple[dict, dict, bool]:
    answers = _bounded({repo: functools.partial(listed, repo) for repo in repos})
    listings = {repo: files for repo, (files, _from_hub, _commit) in answers.items()}
    commits = {repo: commit for repo, (_files, _from_hub, commit) in answers.items()}
    return listings, *_community_headers(listings, network and not hf_env_offline(), commits)


def _build_with(
    network: bool, specs_dir: Optional[Path], listed: Callable, others: Future
) -> tuple[AudioCatalogResponse, bool]:
    index = acm.runtime_specs()
    files: list[RepoFile] = []
    from_hub, commit = False, ""
    try:
        # Anonymous (False): public repo, so neither cache nor saved file holds a token.
        files, from_hub, commit = listed(AUDIO_CPP_REPO)
    except Exception as exc:  # noqa: BLE001 - no listing at all degrades to the saved one
        logger.debug("audio.cpp catalog: umbrella listing failed: %s", exc)
    saved = _read_saved()
    saved_folders = saved.get("folders", {})
    if from_hub:
        source, fetched_at, folders = "hub", time.time(), _group(files)
    elif saved_folders:
        source, fetched_at = "saved", saved["fetched_at"]
        folders = {name: entry[0] for name, entry in saved_folders.items()}
    else:
        source, fetched_at, folders = "cache", time.time(), _group(files)
    targets, community = _spec_targets(index, list(folders))
    try:
        snapshots = acm.snapshot_dirs(AUDIO_CPP_REPO)
    except Exception:  # noqa: BLE001 - no cache: nothing downloaded to read
        snapshots = []
    found: dict[str, tuple[Optional[str], Optional[dict]]] = {}
    probes: dict[str, Callable[[], Any]] = {}
    online = network and not hf_env_offline()
    # If a family's spec places other folders only, the name hint is wrong; read the header.
    placed = set(targets.values())
    for name, folder_files in folders.items():
        if name in targets:
            found[name] = (targets[name], None)
            continue
        local = [s / f.path for f in folder_files if f.path.endswith(".gguf") for s in snapshots]
        local = next((p for p in local if p.is_file()), None)
        header = acm.read_local_header(local) if local is not None else None
        if header is not None and header.is_audio_cpp and header.family:
            found[name] = (header.family, header.spec)
            continue
        family = acm.family_from_names((name, *(Path(f.path).name for f in folder_files)))
        family = None if family in placed else family
        _files, saved_family, saved_spec = saved_folders.get(name) or ((), None, None)
        if family not in acm.FAMILIES and family not in index and saved_family:
            found[name] = (saved_family, _dict(saved_spec) or None)
            continue
        found[name] = (family, None)
        if family in acm.FAMILIES or family in index or not online or len(probes) >= _MAX_PROBES:
            continue
        variants = sorted(acm._single_file_variants(folder_files, name), key = acm._variant_rank)
        if variants:
            probes[name] = lambda file = variants[0].files[0]: remote_header(
                AUDIO_CPP_REPO, file, commit
            )
    answered = _bounded(probes)
    for name, header in answered.items():
        if header is not None and header.is_audio_cpp and header.family:
            found[name] = (header.family, header.spec if isinstance(header.spec, dict) else None)
    if source == "hub":
        _write_saved(fetched_at, folders, found)
    rows = []
    for name in sorted(folders, key = str.lower):
        family, spec = found.get(name, (None, None))
        if family and not _FAMILY_RE.match(family):
            family = None
        spec = index.get(family or "") or spec
        header = AudioCppHeader(acm.AUDIO_CPP_ARCHITECTURE, family, spec)
        model_id = f"{AUDIO_CPP_REPO}/{name}"
        rows.append(catalog_row(model_id, family, spec, folders[name], lambda _files, h = header: h))
    listings, headers, read_all = others.result()
    for repo in sorted(community, key = str.lower):
        family = community[repo][0]
        read = _reader(headers.get(repo, {}))
        rows.append(catalog_row(repo, family, index.get(family), listings.get(repo) or [], read))
    payload = AudioCatalogResponse(
        source = source,
        fetched_at = fetched_at,
        runtime_specs = specs_dir is not None,
        models = rows,
    )
    return payload, len(answered) == len(probes) and read_all


def remote_header(
    repo: str,
    file: RepoFile,
    commit: str = "",
) -> Optional[AudioCppHeader]:
    return acm.read_remote_header(
        repo,
        file.path,
        False,
        size = file.size or None,
        sha256 = file.sha256,
        revision = commit or None,
    )


def _reader(headers: dict[str, AudioCppHeader]) -> acm.HeaderReader:
    return lambda files: next((headers[f.path] for f in files if f.path in headers), None)


def _community_headers(
    listings: dict[str, list[RepoFile]], online: bool, commits: dict[str, str]
) -> tuple[dict[str, dict[str, AudioCppHeader]], bool]:
    jobs: dict[tuple[str, str], Callable[[], Any]] = {}
    for repo, files in listings.items():
        named = acm.spec_named_files(repo)
        ggufs = [f for f in files if f.path.lower().endswith(".gguf")]
        for group in acm.model_groups(ggufs):
            if online and not any(f.path.lower() in named for f in group):
                jobs[(repo, group[0].path)] = functools.partial(
                    remote_header, repo, group[0], commits.get(repo, "")
                )
    asked = dict(list(jobs.items())[:_MAX_COMMUNITY_PROBES])
    out: dict[str, dict[str, AudioCppHeader]] = {}
    answered = _bounded(asked)
    for (repo, path), header in answered.items():
        if header is not None:
            out.setdefault(repo, {})[path] = header
    return out, len(answered) == len(asked)
