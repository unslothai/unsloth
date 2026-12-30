# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
import structlog
import threading
from contextvars import ContextVar
import time
from loggers import get_logger
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional, Union
import shutil
import tempfile
from utils.paths.path_utils import is_appledouble_metadata, names_own_place
from hub.utils.hf_errors import modelscope_missing
from . import auth_safe

AuthSafeRedirectHandler = auth_safe.AuthSafeRedirectHandler
auth_safe_open = auth_safe.auth_safe_open


logger = get_logger(__name__)


# Offline loads must never touch the network: dead DNS hangs on hub retries.
_HF_OFFLINE_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def hf_env_offline() -> bool:
    """Counts force_hf_offline windows: spawn briefly restores user env values."""
    scoped = hub_offline_scope()
    if scoped is not None:
        return scoped or hf_user_offline()
    if force_hf_offline_active():
        return True
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(var, "").strip().lower() in _HF_OFFLINE_TRUE_VALUES:
            return True
    return False


def package_installs_offline() -> bool:
    """True for operator-set HF offline or UV_OFFLINE; auto-set HF offline says nothing of GitHub or PyPI."""
    from utils.wheel_utils import hf_offline_auto_set, uv_offline

    if hf_offline_auto_set():
        return uv_offline()
    return hf_env_offline() or uv_offline()


def anonymous_and_offline(hf_token, *, repo_id: Optional[str] = None) -> bool:
    """token=False denies auth, not the cache."""
    from hub.utils.hf_tokens import cached_read_refused, is_anonymous

    if not is_anonymous(hf_token):
        return False
    if not hf_env_offline():
        return False
    if repo_id is None:
        return True
    # These routes read whatever the cache holds.
    return cached_read_refused(
        hf_token,
        repo_id = repo_id,
        is_cached = lambda: True,
        offline = True,
    )


def canonical_model_repo_id(model_name: str) -> str:
    return model_name.strip()


def hf_endpoint_url() -> str:
    endpoint = (os.environ.get("HF_ENDPOINT") or "").strip() or "https://huggingface.co"
    return endpoint if "://" in endpoint else "https://" + endpoint


def hf_endpoint_host() -> str:
    try:
        from urllib.parse import urlparse
        return urlparse(hf_endpoint_url()).hostname or "huggingface.co"
    except Exception:
        return "huggingface.co"


def _stdlib_proxy_for_url(url: str) -> Optional[str]:
    """huggingface_hub 1.x dropped requests; proxy-only setups must not look proxyless."""
    from urllib.parse import urlparse
    from urllib.request import getproxies, proxy_bypass

    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        return None
    try:
        if proxy_bypass(host):
            return None
    except Exception:
        pass
    proxies = {k.lower(): v for k, v in getproxies().items()}
    scheme = (parsed.scheme or "https").lower()
    for key in (f"{scheme}://{host}", scheme, "all"):
        value = proxies.get(key)
        if value:
            return value
    return None


def hf_proxy_for_endpoint(endpoint: Optional[str] = None) -> Optional[str]:
    from urllib.request import getproxies

    url = endpoint or hf_endpoint_url()
    # Without a proxy requests has the same answer, and loads four native files for it.
    if not getproxies():
        return None
    try:
        from requests.utils import get_environ_proxies, select_proxy
        return select_proxy(url, get_environ_proxies(url))
    except ImportError:
        pass
    except Exception:
        return None
    try:
        return _stdlib_proxy_for_url(url)
    except Exception:
        return None


def hf_proxy_usable_by_urllib(proxy: Optional[str]) -> bool:
    """urllib speaks only http/https; a socks proxy would read as no egress."""
    if not proxy:
        return True
    from urllib.parse import urlparse

    scheme = urlparse(proxy if "://" in proxy else "http://" + proxy).scheme.lower()
    return scheme in ("http", "https")


def hf_proxy_configured() -> bool:
    return hf_proxy_for_endpoint() is not None


def call_with_deadline(
    fn,
    timeout_s: float,
    *,
    name: str = "deadline-call",
):
    """A timed-out worker is abandoned, not stopped, so keep fn short."""
    import contextvars

    outcome: dict = {}
    context = contextvars.copy_context()

    def _run() -> None:
        try:
            outcome["value"] = context.run(fn)
        except BaseException as exc:  # noqa: BLE001 - re-raised below, in the caller
            outcome["error"] = exc

    t = threading.Thread(target = _run, daemon = True, name = name)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError(f"call did not finish within {timeout_s}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def dns_host_dead(host: str, timeout: float = 2.0) -> bool:
    """A missed deadline is not proof of dead DNS."""
    result: list = [None]

    def _probe() -> None:
        import socket as _socket
        try:
            _socket.getaddrinfo(host, None)
            result[0] = False
        except Exception:
            result[0] = True

    t = threading.Thread(target = _probe, daemon = True)
    t.start()
    t.join(timeout)
    return False if result[0] is None else result[0]


def hf_connect_target(endpoint: Optional[str] = None):
    from urllib.parse import urlparse

    url = endpoint or hf_endpoint_url()
    parsed = urlparse(url)
    default_port = 443 if parsed.scheme == "https" else 80
    try:
        proxy = hf_proxy_for_endpoint(url)
        if proxy:
            p = urlparse(proxy if "://" in proxy else "http://" + proxy)
            # An https:// proxy without a port listens on 443.
            return p.hostname, p.port or (443 if p.scheme == "https" else 80)
    except Exception:
        pass
    return parsed.hostname, parsed.port or default_port


def hf_tcp_reachable(timeout: float = 3.0, endpoint: Optional[str] = None) -> bool:
    """A refused connection counts as reachable."""
    import socket as _socket

    host, port = hf_connect_target(endpoint)
    if not host:
        return True
    try:
        with _socket.create_connection((host, port), timeout = timeout):
            return True
    except ConnectionRefusedError:
        return True
    except OSError:
        return False
    except Exception:
        return True


def hf_dns_dead(timeout: float = 2.0) -> bool:
    if hf_proxy_configured():
        return False
    return dns_host_dead(hf_endpoint_host(), timeout)


# Short TTL both ways: stale verdicts miss unplugging and reconnection.
_HF_REACHABILITY_TTL_S = 5.0
_hf_reachability: Optional[tuple] = None
_hf_reachability_lock = threading.Lock()


def _reachability_fresh(entry) -> bool:
    return entry is not None and (time.monotonic() - entry[0]) < _HF_REACHABILITY_TTL_S


def hf_probe_disabled() -> bool:
    return os.environ.get("UNSLOTH_OFFLINE_PROBE", "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }


# Pin per request: a slow one outlives the TTL and guards could disagree.
_hf_reachability_pin: "ContextVar[Optional[list]]" = ContextVar("hf_reachability_pin", default = None)


@contextmanager
def pinned_hf_reachability(verdict: Optional[bool] = None):
    token = _hf_reachability_pin.set([] if verdict is None else [verdict])
    try:
        yield
    finally:
        _hf_reachability_pin.reset(token)


def _pin_reachability(verdict: bool) -> bool:
    pinned = _hf_reachability_pin.get()
    if pinned is not None and not pinned:
        pinned.append(verdict)
    return verdict


def hf_reachability_memo() -> Optional[bool]:
    pinned = _hf_reachability_pin.get()
    if pinned:
        return pinned[0]
    cached = _hf_reachability
    if not _reachability_fresh(cached):
        return None
    # A memo answer must pin too.
    return _pin_reachability(cached[1])


def reset_hf_reachability_cache() -> None:
    global _hf_reachability
    with _hf_reachability_lock:
        _hf_reachability = None


def hf_unreachable(timeout: int = 3) -> bool:
    """Probes past DNS: WAN outages and captive portals still resolve names."""
    if hf_probe_disabled():
        # Pinning here would make later guards skip the DNS check.
        return False

    pinned = _hf_reachability_pin.get()
    if pinned:
        return pinned[0]

    global _hf_reachability
    cached = _hf_reachability
    if _reachability_fresh(cached):
        return _pin_reachability(cached[1])

    with _hf_reachability_lock:
        cached = _hf_reachability
        if _reachability_fresh(cached):
            return _pin_reachability(cached[1])
        try:
            from utils.transformers_version import hf_endpoint_unreachable

            # An ambiguous answer must not force offline.
            unreachable = hf_endpoint_unreachable(
                timeout,
                gateway_errors_offline = False,
                proxy_timeouts_offline = False,
            )
        except Exception:
            unreachable = False
        _hf_reachability = (time.monotonic(), unreachable)
        return _pin_reachability(unreachable)


def _reset_hf_sessions() -> None:
    try:
        from huggingface_hub.utils import _http

        for name in ("_get_session_from_cache", "get_session"):
            cache_clear = getattr(getattr(_http, name, None), "cache_clear", None)
            if cache_clear is not None:
                cache_clear()
        reset = getattr(_http, "reset_sessions", None)
        if reset is not None:
            reset()
    except Exception:
        pass


# Process-global, so nested/concurrent loads refcount the restore.
_force_offline_depth = 0
_force_offline_saved: list = []
_force_offline_saved_env: dict = {}
# Spawn contexts can nest while holding this lock through Process.start().
_force_offline_lock = threading.RLock()

_OFFLINE_ENV_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
_OFFLINE_CONSTANTS = (
    ("huggingface_hub.constants", ("HF_HUB_OFFLINE",)),
    ("transformers.utils.hub", ("_is_offline_mode", "OFFLINE")),
)


_hub_offline_scope: "ContextVar[Union[bool, Callable[[], bool], None]]" = ContextVar(
    "hub_offline_scope", default = None
)
_offline_switch_users = 0


class _OfflineSwitch:
    def __init__(self, constant) -> None:
        self.constant = constant

    def __bool__(self) -> bool:
        scoped = hub_offline_scope()
        if scoped is None:
            scoped = _force_offline_depth > 0
        return scoped or bool(self.constant)

    def __eq__(self, other) -> bool:
        return bool(self) == other

    def __hash__(self) -> int:
        return hash(bool(self))

    def __repr__(self) -> str:
        return repr(bool(self))


def _use_offline_switch(*, import_all: bool) -> None:
    """Call under _force_offline_lock."""
    global _offline_switch_users
    import importlib

    for mod_name, attrs in _OFFLINE_CONSTANTS:
        mod = sys.modules.get(mod_name)
        if mod is None and (import_all or mod_name.startswith("huggingface_hub")):
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
        for attr in attrs:
            constant = getattr(mod, attr, None)
            if constant is not None and not isinstance(constant, _OfflineSwitch):
                _force_offline_saved.append((mod, attr, constant))
                setattr(mod, attr, _OfflineSwitch(constant))
    _offline_switch_users += 1


def _release_offline_switch() -> None:
    global _offline_switch_users
    _offline_switch_users -= 1
    if _offline_switch_users == 0:
        for mod, attr, constant in _force_offline_saved:
            setattr(mod, attr, constant)
        _force_offline_saved.clear()


def hub_offline_scope() -> Optional[bool]:
    scoped = _hub_offline_scope.get()
    return scoped() if callable(scoped) else scoped


@contextmanager
def hub_scope(offline: Union[bool, Callable[[], bool]]):
    """The user's offline mode still wins over offline=False; a callable can go offline midway."""
    with _force_offline_lock:
        _use_offline_switch(import_all = False)
    token = _hub_offline_scope.set(offline)
    _reset_hf_sessions()
    try:
        yield
    finally:
        _hub_offline_scope.reset(token)
        with _force_offline_lock:
            _release_offline_switch()
        _reset_hf_sessions()


def force_hf_offline_active() -> bool:
    """Lock-free: the spawn context holds the lock across Process.start()."""
    return _force_offline_depth > 0


def hf_user_offline() -> bool:
    """Reads saved values so a forced window does not look user-set."""
    env = _force_offline_saved_env if _force_offline_depth > 0 else os.environ
    return any(
        str(env.get(var) or "").strip().lower() in _HF_OFFLINE_TRUE_VALUES
        for var in _OFFLINE_ENV_KEYS
    )


def force_hf_offline_state() -> tuple[bool, bool]:
    with _force_offline_lock:
        if _force_offline_depth > 0:
            return True, _force_offline_saved_env.get("HF_HUB_OFFLINE") is not None
        return False, "HF_HUB_OFFLINE" in os.environ


def _restore_saved_offline_env(environment) -> None:
    for key in _OFFLINE_ENV_KEYS:
        value = _force_offline_saved_env.get(key)
        if value is None:
            environment.pop(key, None)
        else:
            environment[key] = value
    # Hub ignores TRANSFORMERS_OFFLINE, so preserve that user intent in children.
    if (
        "HF_HUB_OFFLINE" not in environment
        and str(environment.get("TRANSFORMERS_OFFLINE", "")).strip().lower()
        in _HF_OFFLINE_TRUE_VALUES
    ):
        environment["HF_HUB_OFFLINE"] = "1"


def hf_environment_for_spawn() -> dict[str, str]:
    return hf_environment_scrubbed(os.environ)


def hf_environment_scrubbed(base) -> dict[str, str]:
    """Stops children inheriting our forced offline values."""
    with _force_offline_lock:
        environment = dict(base)
        if _force_offline_depth > 0:
            _restore_saved_offline_env(environment)
        return environment


@contextmanager
def hf_environment_restored_for_spawn():
    with _force_offline_lock:
        if _force_offline_depth == 0:
            yield
            return

        missing = object()
        forced_environment = {key: os.environ.get(key, missing) for key in _OFFLINE_ENV_KEYS}
        _restore_saved_offline_env(os.environ)
        try:
            yield
        finally:
            for key, value in forced_environment.items():
                if value is missing:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


@contextmanager
def force_hf_offline():
    """Env vars are too late: offline constants are read at import, sessions cached."""
    global _force_offline_depth, _force_offline_saved_env

    with _force_offline_lock:
        # First, so its imports do not read our forced "1" as the user's.
        _use_offline_switch(import_all = True)
        if _force_offline_depth == 0:
            _force_offline_saved_env = {key: os.environ.get(key) for key in _OFFLINE_ENV_KEYS}
            for key in _OFFLINE_ENV_KEYS:
                os.environ[key] = "1"
        _force_offline_depth += 1
        if _force_offline_depth == 1:
            _reset_hf_sessions()
    try:
        yield
    finally:
        with _force_offline_lock:
            _force_offline_depth -= 1
            if _force_offline_depth == 0:
                for key, val in _force_offline_saved_env.items():
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val
                _force_offline_saved_env = {}
            _release_offline_switch()
            if _force_offline_depth == 0:
                _reset_hf_sessions()


def st_repo_id_candidates(model_name: str) -> list:
    name = (model_name or "").strip().strip("/")
    if not name:
        return []
    candidates = [name]
    if "/" not in name:
        candidates.append(f"sentence-transformers/{name}")
    return candidates


def _expand_path(raw: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(raw)))


def _hf_cache_roots() -> list:
    """Selected cache first: after a no-restart switch the process env is stale."""
    roots: list = []
    seen: set = set()

    def _add(path) -> None:
        if path is None:
            return
        expanded = _expand_path(str(path))
        key = str(expanded)
        if key not in seen:
            seen.add(key)
            roots.append(expanded)

    try:
        from utils.hf_cache_settings import get_hf_cache_paths
        _add(get_hf_cache_paths().hub_cache)
    except Exception:
        pass

    if st_home := os.environ.get("SENTENCE_TRANSFORMERS_HOME"):
        _add(st_home)
    if hub := (os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")):
        _add(hub)
    if hf_home := os.environ.get("HF_HOME"):
        _add(_expand_path(hf_home) / "hub")
    if not roots:
        _add(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


_DEFAULT_HF_CACHE_ROOTS = _hf_cache_roots


ST_WEIGHT_SUFFIXES = (".safetensors", ".bin")


def is_st_weight_name(basename: str) -> bool:
    """.bin is filtered by prefix since tokenizer.bin is not a weight."""
    name = basename.lower()
    for suffix in ST_WEIGHT_SUFFIXES:
        if not name.endswith(suffix):
            continue
        if suffix == ".bin":
            return name.startswith(("pytorch_model", "model", "adapter_model", "consolidated"))
        return True
    return False


def _has_loadable_st_weights(snapshot: Path, candidate: str) -> bool:
    try:
        if not any(is_st_weight_name(p.name) and p.is_file() for p in snapshot.rglob("*")):
            return False
    except OSError:
        return False
    # An alias lookup could validate another cache root's copy, not the one loaded.
    return snapshot_is_loadable(snapshot, candidate)


def cached_st_source(model_name: str) -> Optional[tuple]:
    """A literal slashless id often does not exist, so try candidates."""
    for candidate in st_repo_id_candidates(model_name):
        # Exact only: alias lookup could pair a snapshot with the wrong repo id.
        if hf_cache_snapshot_dir_for_repo is not _DEFAULT_HF_CACHE_SNAPSHOT_DIR_FOR_REPO:
            snapshot = hf_cache_snapshot_dir_for_repo(candidate)
            if snapshot is not None and _has_loadable_st_weights(snapshot, candidate):
                return (candidate, snapshot)
            continue
        snapshot = _find_snapshot_in_roots(
            candidate, lambda snap, c = candidate: _has_loadable_st_weights(snap, c)
        )
        if snapshot is not None:
            return (candidate, snapshot)
    return None


def cached_st_repo(model_name: str) -> Optional[str]:
    source = cached_st_source(model_name)
    return source[0] if source else None


def snapshot_has_st_weights(model_name: str) -> bool:
    return cached_st_source(model_name) is not None


def _repo_folder_name(repo_id: str) -> str:
    try:
        from huggingface_hub.file_download import repo_folder_name
    except Exception:
        return "models--" + repo_id.replace("/", "--")
    return repo_folder_name(repo_id = repo_id, repo_type = "model")


def _safe_repo_folder_name(repo_id: str) -> Optional[str]:
    try:
        return _repo_folder_name(repo_id)
    # HFValidationError is a ValueError: audio.cpp three-part ids have no cache dir.
    except (OSError, ValueError):
        return None


def _snapshot_in_repo_dir(repo_dir: Path) -> Optional[Path]:
    from core.inference.model_cache_search import snapshot_in_repo_dir

    return snapshot_in_repo_dir(repo_dir)


def _snapshot_in_root(cache_root: Path, repo_id: str) -> Optional[Path]:
    folder_name = _safe_repo_folder_name(repo_id)
    if folder_name is None:
        return None
    try:
        return _snapshot_in_repo_dir(cache_root / folder_name)
    except (OSError, ValueError):
        return None


def _iter_snapshots_in_root(cache_root: Path, repo_id: str):
    folder_name = _safe_repo_folder_name(repo_id)
    if folder_name is None:
        return
    from core.inference.model_cache_search import iter_hub_cache_snapshots

    yield from iter_hub_cache_snapshots(cache_root, repo_id, folder_name = folder_name)


def _find_snapshot_in_roots(repo_id: str, accept: Callable[[Path], bool]) -> Optional[Path]:
    folder_name = _safe_repo_folder_name(repo_id)
    if folder_name is None:
        return None
    for cache_root in _hf_cache_roots():
        for snapshot in _iter_snapshots_in_root(cache_root, repo_id):
            if accept(snapshot):
                return snapshot
    if _hf_cache_roots is _DEFAULT_HF_CACHE_ROOTS:
        from core.inference import model_cache_search

        return model_cache_search.find_snapshot_in_other_locations(
            repo_id,
            lambda snapshot: snapshot if accept(snapshot) else None,
            folder_name = folder_name,
        )
    return None


def hf_cache_snapshot_dir_for_repo(repo_id: str) -> Optional[Path]:
    """No aliases: naming which repo gave the weights needs this."""
    return _find_snapshot_in_roots(repo_id, lambda _snap: True)


_DEFAULT_HF_CACHE_SNAPSHOT_DIR_FOR_REPO = hf_cache_snapshot_dir_for_repo


def hf_cache_snapshot_dir(model_name: str) -> Optional[Path]:
    for cache_root in _hf_cache_roots():
        for repo_id in st_repo_id_candidates(model_name):
            for snapshot in _iter_snapshots_in_root(cache_root, repo_id):
                return snapshot
    candidates = [
        repo_id
        for repo_id in st_repo_id_candidates(model_name)
        if _safe_repo_folder_name(repo_id) is not None
    ]
    if _hf_cache_roots is _DEFAULT_HF_CACHE_ROOTS and candidates:
        from core.inference import model_cache_search

        def _probe(target: tuple[Path, str]) -> Optional[Path]:
            for snapshot in _iter_snapshots_in_root(target[0], target[1]):
                return snapshot
            return None

        return model_cache_search.search_other_locations(
            lambda listing: dict.fromkeys(
                (hub_cache, repo_id)
                for repo_id in candidates
                for hub_cache in listing.caches_holding(repo_id)
            ),
            _probe,
        )
    return None


_LOADABLE_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".gguf", ".pt", ".pth", ".ckpt"})


def checkpoint_directory_is_complete(root: Path, weights = None) -> bool:
    from hub.utils.inventory_scan import snapshot_holds_a_complete_payload

    if weights is None:
        weights = [
            path
            for path in root.rglob("*")
            if path.suffix.lower() in _LOADABLE_WEIGHT_SUFFIXES
            and path.is_file()
            and not is_appledouble_metadata(path)
        ]
    if (root / "modules.json").is_file():
        import json
        from pathlib import PurePosixPath

        try:
            modules = json.loads((root / "modules.json").read_text(encoding = "utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return False
        roots = []
        for module in modules if isinstance(modules, list) else []:
            value = module.get("path") if isinstance(module, dict) else None
            if not isinstance(value, str) or "\\" in value:
                continue
            relative = PurePosixPath(value or ".")
            if names_own_place(value) or ".." in relative.parts:
                continue
            module_root = root.joinpath(*relative.parts)
            # sentence-transformers before 6 saves no Normalize files, so its folder may be absent.
            fileless = str(module.get("type")).rpartition(".")[2] == "Normalize"
            if module_root != root and not module_root.is_dir() and not fileless:
                return False
            if any(path == module_root or module_root in path.parents for path in weights):
                roots.append(module_root)
        if roots:
            return all(snapshot_holds_a_complete_payload(r, quants = False) for r in roots)
    return snapshot_holds_a_complete_payload(root, quants = False)


def hf_cache_snapshot_is_loadable(model_name: str) -> bool:
    snapshot = hf_cache_snapshot_dir(model_name)
    if snapshot is None:
        return False
    return snapshot_is_loadable(snapshot, model_name)


def active_hf_cache_loadable_snapshot(repo_id: str) -> Optional[Path]:
    try:
        from utils.hf_cache_settings import active_hf_hub_cache
        snapshot = _snapshot_in_root(_expand_path(active_hf_hub_cache()), repo_id)
    except Exception:
        return None
    return snapshot if snapshot is not None and snapshot_is_loadable(snapshot, repo_id) else None


def active_hf_cache_repo_spelling(repo_id: str) -> Optional[str]:
    """Cache dirs are case-sensitive, the Hub is not; another casing re-downloads."""
    if active_hf_cache_loadable_snapshot(repo_id) is not None:
        return repo_id
    try:
        from utils.hf_cache_settings import active_hf_hub_cache

        exact = _repo_folder_name(repo_id)
        wanted = exact.lower()
        prefix = len("models--")
        for repo_dir in _expand_path(active_hf_hub_cache()).iterdir():
            if repo_dir.name.lower() != wanted or repo_dir.name == exact:
                continue
            variant = repo_dir.name[prefix:].replace("--", "/")
            snapshot = _snapshot_in_repo_dir(repo_dir)
            if snapshot is not None and snapshot_is_loadable(snapshot, variant):
                return variant
    except Exception:
        return None
    return None


def snapshot_is_loadable(snapshot, model_name: str) -> bool:
    try:
        has_config = (snapshot / "config.json").is_file() or (snapshot / "modules.json").is_file()
        if not has_config:
            return False

        weights = []
        for path in snapshot.rglob("*"):
            if path.suffix.lower() not in _LOADABLE_WEIGHT_SUFFIXES or not path.is_file():
                continue
            if not is_appledouble_metadata(path):
                weights.append(path)
        if not weights:
            return False

        repo_dir = snapshot.parent.parent
        hub_cache = repo_dir.parent
        repo_id = model_name
        try:
            from huggingface_hub.file_download import repo_folder_name
            for candidate in st_repo_id_candidates(model_name):
                if repo_folder_name(repo_id = candidate, repo_type = "model") == repo_dir.name:
                    repo_id = candidate
                    break
        except Exception:
            pass
        from hub.utils import download_manifest
        from hub.utils.hf_cache_state import snapshot_has_broken_symlinks

        if download_manifest.has_cancel_marker("model", repo_id, None, hub_cache = hub_cache):
            return False
        manifest = download_manifest.read_manifest("model", repo_id, None, hub_cache = hub_cache)
        if manifest is not None:
            # A verified manifest outweighs a stray .incomplete from another job.
            return download_manifest.verify_against_disk(manifest, snapshot).ok
        # Another revision's .incomplete must not condemn this snapshot.
        if snapshot_has_broken_symlinks(snapshot):
            return False

        return checkpoint_directory_is_complete(snapshot, weights)
    except OSError:
        return False
    except Exception:
        # Fail closed, so the loader can't silently reach the network.
        return False


_METAL_QUEUE_DEAD_MARKERS = ("gpu timeout", "submissionsignored")


def is_metal_queue_dead(error: Union[Exception, str]) -> bool:
    """Matches watchdog kills and later refusals, not mlx's wrapper, which also carries recoverable OOM."""
    text = str(error).lower()
    return any(marker in text for marker in _METAL_QUEUE_DEAD_MARKERS)


# Never return raw exception text to clients.
def safe_error_detail(error: Exception, fallback: str = "An internal error occurred") -> str:
    """Lazy import keeps utils free of core at import."""
    try:
        from core.inference.stream_errors import LlamaStreamError  # noqa: PLC0415

        if isinstance(error, LlamaStreamError) and error.friendly:
            return error.friendly
        from core.inference.context_refusal import ContextBudgetExceeded  # noqa: PLC0415

        if isinstance(error, ContextBudgetExceeded):
            return str(error)
    except Exception:  # noqa: BLE001 -- fall through to the generic mapping below
        pass
    text = str(error).lower()
    # Before the connection test, which "GPU Timeout Error" would match.
    if is_metal_queue_dead(error):
        return "The GPU stopped responding. Reload the model to recover."
    if (
        "out of memory" in text
        or "cuda error" in text
        or "unable to allocate" in text
        or "insufficient memory" in text
    ):
        return "Ran out of memory. Try a smaller model or shorter input."
    if (
        isinstance(error, (ConnectionError, TimeoutError))
        or "connection" in text
        or "timed out" in text
        or "timeout" in text
    ):
        return "Could not reach an upstream service. Please try again."
    return fallback


def safe_curated_detail(error: Exception, fallback: str = "An internal error occurred") -> str:
    """Keeps the message, so pass only curated exception types."""
    from utils.native_path_leases import redact_native_paths

    msg = redact_native_paths(str(error)).strip()
    return msg or fallback


def log_and_http_error(
    error: Exception,
    status_code: int,
    public_message: str,
    *,
    event: str = "request_failed",
    log = None,
    headers: Optional[dict] = None,
):
    from fastapi import HTTPException

    emitter = log or logger
    if 400 <= status_code < 500:
        emitter.warning(f"{event}: {error}")
    else:
        emitter.error(f"{event}: {error}", exc_info = error)
    response_error = HTTPException(status_code = status_code, detail = public_message, headers = headers)
    response_error._unsloth_error_logged = True
    return response_error


@contextmanager
def without_hf_auth():
    saved_env = {}
    env_vars = ["HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HOME"]
    for var in env_vars:
        if var in os.environ:
            saved_env[var] = os.environ[var]
            del os.environ[var]

    saved_disable = os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    token_files = []
    token_locations = [
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ]

    for token_loc in token_locations:
        if token_loc.exists():
            temp = tempfile.NamedTemporaryFile(delete = False)
            temp.close()
            shutil.move(str(token_loc), temp.name)
            token_files.append((token_loc, temp.name))

    try:
        yield
    finally:
        for original, temp in token_files:
            try:
                original.parent.mkdir(parents = True, exist_ok = True)
                shutil.move(temp, str(original))
            except Exception as e:
                logger.error(f"Failed to restore token {original}: {e}")

        for var, value in saved_env.items():
            os.environ[var] = value

        if saved_disable is not None:
            os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = saved_disable
        else:
            os.environ.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)


def _is_repo_level_401(error: BaseException, response) -> bool:
    """The Hub also 401s anonymous reads of private or missing repos."""
    if type(error).__name__ != "RepositoryNotFoundError":
        return False
    from hub.utils.hf_tokens import hub_token_rejections

    rejections = hub_token_rejections()
    if rejections is not None and rejections.refused:
        return False
    try:
        reason = str(response.headers.get("X-Error-Message") or "").lower()
    except Exception:
        reason = ""
    return not any(marker in reason for marker in ("token", "credential"))


def is_hf_authentication_error(error: Exception) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        try:
            if (
                status is not None
                and int(status) == 401
                and not _is_repo_level_401(current, response)
            ):
                return True
        except (TypeError, ValueError):
            pass
        message = str(current).lower()
        if "invalid user token" in message or "invalid hf token" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def format_error_message(error: Exception, model_name: str) -> str:
    """Friendly text, e.g. for a missing modelscope package"""
    missing = modelscope_missing(error)
    if missing:
        return missing

    error_str = str(error).lower()
    model_short = model_name.split("/")[-1] if "/" in model_name else model_name

    if "repository not found" in error_str or "404" in error_str:
        return f"Model '{model_short}' not found. Check the model name."

    if "401" in error_str or "unauthorized" in error_str:
        return f"Authentication failed for '{model_short}'. Please provide a valid HF token."

    if "gated" in error_str or "access to model" in error_str:
        return f"Model '{model_short}' requires authentication. Please provide a valid HF token."

    if "invalid user token" in error_str:
        return "Invalid HF token. Please check your token and try again."

    if (
        "out of memory" in error_str
        or "out of device memory" in error_str
        or "out_of_device_memory" in error_str
        or "out_of_host_memory" in error_str
        or "not enough memory" in error_str
        or "cannot allocate memory" in error_str
        or "memory allocation failed" in error_str
        or "cublas_status_alloc_failed" in error_str
        or ("cuda error" in error_str and "alloc" in error_str)
        or ("xpu" in error_str and ("alloc" in error_str or "memory" in error_str))
        or isinstance(error, MemoryError)
        or ("mlx" in error_str and ("memory" in error_str or "allocate" in error_str))
    ):
        from utils.hardware import get_device

        device = get_device()
        device_label = {
            "cuda": "GPU",
            "xpu": "Intel GPU",
            "mlx": "Apple Silicon GPU",
            "cpu": "system",
        }.get(device.value, "GPU")
        return f"Not enough {device_label} memory to load '{model_short}'. Try a smaller model or free memory."

    return str(error)
