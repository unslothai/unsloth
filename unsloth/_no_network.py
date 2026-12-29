# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Without a network a model on disk loads at once; huggingface_hub repeats each request five times, 23 seconds long."""

import contextlib
import errno
import functools
import gc
import json
import os
import re
import socket
import threading
import time

_OFFLINE_ENV_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")

_PREQUANTIZED = re.compile(r"(-unsloth)?-bnb-4bit$", re.IGNORECASE)

_FOUND = []  # threads that load offline without having been asked to
_ONLINE = []  # threads whose load needs the Hub
_LOADING = []  # threads in any load
_lock = threading.RLock()
_cache_is_back = threading.Condition(_lock)
_force_offline_depth = 0
_before = None  # what to restore, while offline
_default_cache = None  # the thread whose lookups search another folder, and what to restore

# connect() gives these at once with no route. Not EADDRNOTAVAIL: a busy computer, out of ports, gives it too.
_NO_ROUTE = tuple(
    getattr(errno, name)
    for name in ("ENETUNREACH", "EHOSTUNREACH", "ENETDOWN")
    if hasattr(errno, name)
)


def _look_up(host, port, seconds):
    """getaddrinfo takes no timeout, and its own can be 10 seconds and more for each name server."""
    answer = []

    def ask():
        try:
            answer.append(socket.getaddrinfo(host, port, type = socket.SOCK_STREAM))
        except Exception as error:
            answer.append(error)

    thread = threading.Thread(target = ask, daemon = True)
    thread.start()
    thread.join(seconds)
    if not answer:
        raise TimeoutError
    if isinstance(answer[0], Exception):
        raise answer[0]
    return answer[0]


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
    left = 2.0
    for wait in (0.5, 1.5, None):
        start = time.monotonic()
        try:
            found = _look_up(url.hostname, port, left)
            break
        except TimeoutError:
            return False
        except socket.gaierror:
            left -= time.monotonic() - start
            if left <= 0:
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


def _repo_needed(name):
    """A folder needs the Hub only for the base model of an adapter."""
    if not isinstance(name, (str, os.PathLike)) or not os.path.isdir(name):
        return name
    config = os.path.join(name, "adapter_config.json")
    if not os.path.isfile(config):
        return None
    with open(config, encoding = "utf-8") as file:
        base = json.load(file).get("base_model_name_or_path")
    return None if base and os.path.isdir(base) else base


def _on_disk(name, cache_dir = None):
    if not isinstance(name, (str, os.PathLike)) or not str(name):
        return False
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    folder = repo_folder_name(repo_id = str(name), repo_type = "model")
    snapshots = os.path.join(cache_dir or constants.HF_HUB_CACHE, folder, "snapshots")
    return os.path.isdir(snapshots) and bool(os.listdir(snapshots))


def _user_asked(kwargs):
    from huggingface_hub import constants

    if kwargs.get("local_files_only"):
        return True
    if _before is not None and not _force_offline_depth:
        return False  # offline only because another thread found no network
    return constants.HF_HUB_OFFLINE or any(
        os.environ.get(key, "").strip().lower() in ("1", "true", "yes", "on")
        for key in _OFFLINE_ENV_KEYS
    )


def asked_for_offline(kwargs):
    if threading.get_ident() in _FOUND:
        return False
    return bool(kwargs.get("local_files_only")) or not _FOUND


def _no_network_but_on_disk(args, kwargs, also):
    try:
        name = _repo_needed(args[0] if args else kwargs.get("model_name"))
        cache_dir = kwargs.get("cache_dir") or kwargs.get("cache_folder")
        names = [name, *(also(name) if also else ())]
        if isinstance(name, str):
            names.append(_PREQUANTIZED.sub("", name))
        if (
            kwargs.get("proxies")  # they may find the Hub where this computer does not
            or not any(_on_disk(repo, cache_dir) for repo in names)
            or not no_network()
        ):
            return False
    except Exception:
        return False
    print(
        "Unsloth: No network, so the model loads from the files on this computer. "
        "HF_HUB_OFFLINE=1 skips this check, UNSLOTH_NO_NETWORK_CHECK=0 makes every request as before."
    )
    return True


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


def _set_offline():
    """Under _lock. A missing network turns the switch on only while no load needs the Hub."""
    global _before
    on = bool(_force_offline_depth or (_FOUND and not _ONLINE))
    if on == (_before is not None):
        return
    if on:
        import huggingface_hub.constants as constants

        owners, flags = [constants], []
        try:
            import transformers.utils.hub as hub
            owners.append(hub)
        except Exception:
            pass
        for owner in owners:
            for name in ("HF_HUB_OFFLINE", "_is_offline_mode", "OFFLINE"):
                if name in vars(owner):
                    flags.append((owner, name, vars(owner)[name]))
        _before = flags, {key: os.environ.get(key) for key in _OFFLINE_ENV_KEYS}
        for owner, name, _ in flags:
            setattr(owner, name, True)
        os.environ.update(dict.fromkeys(_OFFLINE_ENV_KEYS, "1"))
    else:
        flags, env = _before
        _before = None
        for owner, name, value in flags:
            setattr(owner, name, value)
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    reset_hf_sessions()


@contextlib.contextmanager
def force_hf_offline():
    """local_files_only is not enough: transformers < 5 still pings /api/models. Process-global."""
    global _force_offline_depth
    asked = int(threading.get_ident() not in _FOUND)
    with _lock:
        _force_offline_depth += asked
        _set_offline()
    try:
        yield
    finally:
        with _lock:
            _force_offline_depth -= asked
            _set_offline()


def _another_thread_loads():
    return any(thread != threading.get_ident() for thread in _LOADING)


@contextlib.contextmanager
def _a_load():
    """The default cache is process-global: a load that starts while another thread has changed it waits."""
    me = threading.get_ident()
    with _cache_is_back:
        _cache_is_back.wait_for(lambda: _default_cache is None or _default_cache[0] == me)
        _LOADING.append(me)
    try:
        yield
    finally:
        with _lock:
            _LOADING.remove(me)


@contextlib.contextmanager
def default_cache_is(folder):
    """Lookups that name no cache_dir search `folder`, unless another thread loads: it needs the real one."""
    global _default_cache
    import huggingface_hub.constants as constants
    import transformers.utils.hub as hub

    with _lock:
        mine = _default_cache is None and not _another_thread_loads()
        if mine:
            # transformers < 5 keeps the path under a name of its own.
            before = [
                (owner, name, vars(owner)[name])
                for owner in (constants, hub)
                for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE")
                if name in vars(owner)
            ]
            _default_cache = threading.get_ident(), before
            for owner, name, _ in before:
                setattr(owner, name, os.fspath(folder))
    try:
        yield
    finally:
        if mine:
            with _cache_is_back:
                for owner, name, value in before:
                    setattr(owner, name, value)
                _default_cache = None
                _cache_is_back.notify_all()


def is_another_cache(folder):
    """True for a Hub cache folder that is not the default one, if lookups can be sent there now."""
    from huggingface_hub import constants

    if _default_cache is not None or _another_thread_loads():
        return False
    if not folder or not os.path.isdir(folder):
        return False
    if os.path.realpath(folder) == os.path.realpath(constants.HF_HUB_CACHE):
        return False
    return any(name.startswith("models--") for name in os.listdir(folder))


def cache_with_the_base_of(model):
    """An offline merge reads the base model from the default cache; if only the load's cache_dir has it, from there."""
    from huggingface_hub import constants

    folder = getattr(model, "_unsloth_hub_cache_dir", None)
    name = getattr(getattr(model, "config", None), "_name_or_path", None)
    if name and constants.HF_HUB_OFFLINE and is_another_cache(folder):
        from .models.loader_utils import _complete_in_cache

        # Weights too: an online load with cache_dir leaves the config alone in the default cache.
        for repo in (_PREQUANTIZED.sub("", name), name):
            if _complete_in_cache(repo):
                break
            if _complete_in_cache(repo, folder):
                return default_cache_is(folder)
    return contextlib.nullcontext()


@contextlib.contextmanager
def _this_thread(threads):
    me = threading.get_ident()
    with _lock:
        threads.append(me)
        _set_offline()
    try:
        yield
    finally:
        with _lock:
            threads.remove(me)
            _set_offline()


def lacks_a_file(error):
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
        with _a_load():
            return decide(args, kwargs)

    def decide(args, kwargs):
        me = threading.get_ident()
        if (
            os.environ.get("UNSLOTH_NO_NETWORK_CHECK", "1").strip() == "0"
            or me in _FOUND
            or me in _ONLINE
            or _user_asked(kwargs)
        ):
            return load(*args, **kwargs)
        if _no_network_but_on_disk(args, kwargs, also):
            try:
                with _this_thread(_FOUND):
                    return load(*args, **kwargs)
            except Exception as error:
                if not lacks_a_file(error):
                    raise
            # Outside the except, which keeps the failed load's frames and their tensors alive.
            print(
                "Unsloth: The load did not find every file it needs on this computer, so the Hub is asked."
            )
            gc.collect()
        with _this_thread(_ONLINE):
            return load(*args, **kwargs)

    return wrapper
