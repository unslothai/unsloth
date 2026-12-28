# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Without a network a model on disk loads at once; huggingface_hub repeats each request five times, 23 seconds long."""

import contextlib
import errno
import functools
import gc
import os
import re
import socket
import threading
import time

_OFFLINE_ENV_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")

_PREQUANTIZED = re.compile(r"(-unsloth)?-bnb-4bit$", re.IGNORECASE)

_FOUND = []  # threads that load offline without having been asked to
_ONLINE = []  # threads that lacked a file and ask the Hub after all

# connect() gives these at once with no route. Not EADDRNOTAVAIL: a busy computer, out of ports, gives it too.
_NO_ROUTE = tuple(
    getattr(errno, name)
    for name in ("ENETUNREACH", "EHOSTUNREACH", "ENETDOWN")
    if hasattr(errno, name)
)


def no_network():
    from urllib.parse import urlsplit
    from urllib.request import getproxies, proxy_bypass

    from huggingface_hub import constants

    url = urlsplit(constants.ENDPOINT)
    if not url.hostname:
        return False
    port = 80 if url.scheme == "http" else 443
    proxies = getproxies()
    proxy = proxies.get(url.scheme) or proxies.get("all")
    if proxy and not proxy_bypass(url.hostname):
        url = urlsplit(proxy if "://" in proxy else "//" + proxy)
        if not url.hostname:
            return False
    port = url.port or port
    asked = 0.0
    for wait in (0.5, 1.5, None):
        start = time.monotonic()
        try:
            found = socket.getaddrinfo(url.hostname, port, type = socket.SOCK_STREAM)
            break
        except socket.gaierror:
            asked += time.monotonic() - start
            if asked > 2:
                return False  # it waited for a name server, so there is a network
            if wait is None:
                return True
            time.sleep(wait)
    for family, kind, protocol, _, address in found:
        try:
            with socket.socket(family, kind, protocol) as probe:
                probe.setblocking(False)
                if probe.connect_ex(address) not in _NO_ROUTE:
                    return False
        except OSError as error:
            if error.errno != errno.EAFNOSUPPORT:
                return False
    return True


def _on_disk(name, cache_dir = None):
    if not isinstance(name, (str, os.PathLike)) or not str(name):
        return False
    if os.path.isdir(name):
        return True
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    folder = repo_folder_name(repo_id = str(name), repo_type = "model")
    snapshots = os.path.join(cache_dir or constants.HF_HUB_CACHE, folder, "snapshots")
    return os.path.isdir(snapshots) and bool(os.listdir(snapshots))


def _user_asked(kwargs):
    from huggingface_hub import constants
    return bool(
        kwargs.get("local_files_only")
        or constants.HF_HUB_OFFLINE
        or any(
            os.environ.get(key, "").strip().lower() in ("1", "true", "yes", "on")
            for key in _OFFLINE_ENV_KEYS
        )
    )


def asked_for_offline(kwargs):
    if threading.get_ident() in _FOUND:
        return False
    return bool(kwargs.get("local_files_only")) or not _FOUND


def no_network_but_on_disk(
    args,
    kwargs,
    also = None,
):
    if os.environ.get("UNSLOTH_NO_NETWORK_CHECK", "1").strip() == "0":
        return False
    try:
        name = args[0] if args else kwargs.get("model_name")
        cache_dir = kwargs.get("cache_dir") or kwargs.get("cache_folder")
        names = [name, *(also(name) if also else ())]
        if isinstance(name, str):
            names.append(_PREQUANTIZED.sub("", name))
        me, found = threading.get_ident(), bool(_FOUND)
        if (
            me in _FOUND
            or me in _ONLINE
            or kwargs.get("proxies")  # they may find the Hub where this computer does not
            or (kwargs.get("local_files_only") if found else _user_asked(kwargs))
            or not any(_on_disk(repo, cache_dir) for repo in names)
            or not (found or no_network())
        ):
            return False
    except Exception:
        return False
    print(
        "Unsloth: No network, so the model loads from the files on this computer. "
        "HF_HUB_OFFLINE=1 skips this check, UNSLOTH_NO_NETWORK_CHECK=0 makes every request as before."
    )
    return True


_force_offline_lock = threading.RLock()
_force_offline_depth = 0
_force_offline_saved = []
_force_offline_saved_env = {}


def reset_hf_sessions():
    """Hub 0.x bakes the offline adapter into each Session, so cached Sessions must be cleared."""
    try:
        from huggingface_hub.utils._http import reset_sessions
    except Exception:
        try:
            from huggingface_hub.utils import reset_sessions
        except Exception:
            return
    try:
        reset_sessions()
    except Exception:
        pass


@contextlib.contextmanager
def force_hf_offline():
    """local_files_only is not enough: transformers < 5 still pings /api/models. Process-global."""
    global _force_offline_depth, _force_offline_saved, _force_offline_saved_env
    with _force_offline_lock:
        if _force_offline_depth == 0:
            saved = []
            saved_env = {}
            try:
                import huggingface_hub.constants as _hfc
                if hasattr(_hfc, "HF_HUB_OFFLINE"):
                    saved.append((_hfc, "HF_HUB_OFFLINE", _hfc.HF_HUB_OFFLINE))
            except Exception:
                pass
            try:
                import transformers.utils.hub as _tuh
                for _attr in ("_is_offline_mode", "OFFLINE"):
                    if hasattr(_tuh, _attr):
                        saved.append((_tuh, _attr, getattr(_tuh, _attr)))
            except Exception:
                pass
            for _k in _OFFLINE_ENV_KEYS:
                saved_env[_k] = os.environ.get(_k)
                os.environ[_k] = "1"
            for _obj, _attr, _ in saved:
                try:
                    setattr(_obj, _attr, True)
                except Exception:
                    pass
            _force_offline_saved = saved
            _force_offline_saved_env = saved_env
            reset_hf_sessions()
        _force_offline_depth += 1
    try:
        yield
    finally:
        with _force_offline_lock:
            _force_offline_depth -= 1
            if _force_offline_depth == 0:
                for obj, attr, val in _force_offline_saved:
                    try:
                        setattr(obj, attr, val)
                    except Exception:
                        pass
                _force_offline_saved = []
                for _k, _v in _force_offline_saved_env.items():
                    if _v is None:
                        os.environ.pop(_k, None)
                    else:
                        os.environ[_k] = _v
                _force_offline_saved_env = {}
                reset_hf_sessions()


@contextlib.contextmanager
def _this_thread(threads):
    me = threading.get_ident()
    threads.append(me)
    try:
        yield
    finally:
        threads.remove(me)


def _lacks_a_file(error):
    """Transformers reports a file that is not on disk as an OSError, or by using the None it got for the path."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) or (
            isinstance(error, (AttributeError, TypeError, ValueError))
            and "none" in str(error).lower()
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def loads_without_network(load = None, *, also = None):
    if load is None:
        return functools.partial(loads_without_network, also = also)

    @functools.wraps(load)
    def wrapper(*args, **kwargs):
        if not no_network_but_on_disk(args, kwargs, also):
            return load(*args, **kwargs)
        try:
            with _this_thread(_FOUND), force_hf_offline():
                return load(*args, **kwargs)
        except Exception as error:
            if not _lacks_a_file(error):
                raise
        # Outside the except, which keeps the failed load's frames and their tensors alive.
        print(
            "Unsloth: Not all of the model is on this computer, so the Hub is asked for the rest."
        )
        gc.collect()
        with _this_thread(_ONLINE):
            return load(*args, **kwargs)

    return wrapper
