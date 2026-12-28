# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A computer without a network loads a model that is on its disk at once.

huggingface_hub repeats every request that finds no network five times, 23 seconds long, and a load makes several.
"""

import contextlib
import errno
import functools
import os
import socket
import sys
import time

__all__ = ["found_no_network", "loads_without_network", "no_network", "no_network_but_on_disk"]

_FOUND = []  # one entry per load that runs offline without having been asked to

# connect() says these at once where the computer has no network; a slow or busy one says none of them.
_NO_ROUTE = tuple(
    getattr(errno, name)
    for name in ("ENETUNREACH", "EHOSTUNREACH", "ENETDOWN", "EADDRNOTAVAIL")
    if hasattr(errno, name)
)


def no_network():
    """The name of the Hub, or of the proxy before it, does not resolve three times within 2 seconds, or none of its
    addresses has a route.
    Nothing here waits for an answer of the Hub, so a slow network is not taken for none."""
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
        # The proxy looks the Hub up; this computer has to find the proxy only.
        url = urlsplit(proxy if "://" in proxy else "//" + proxy)
        if not url.hostname:
            return False
    port = url.port or port
    start = time.monotonic()
    for wait in (0.5, 1.5, None):
        try:
            found = socket.getaddrinfo(url.hostname, port, type = socket.SOCK_STREAM)
            break
        except socket.gaierror:
            # A lookup that failed after seconds has asked its servers several times itself.
            if wait is None or time.monotonic() - start > 2:
                return True
            time.sleep(wait)
    for family, kind, protocol, _, address in found:
        try:
            with socket.socket(family, kind, protocol) as probe:
                probe.setblocking(False)
                if probe.connect_ex(address) not in _NO_ROUTE:
                    return False
        except OSError:
            continue  # this computer has no IPv6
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


def no_network_but_on_disk(args, kwargs):
    """For from_pretrained's arguments. A model that is not on disk keeps the usual error, which names the network."""
    try:
        from huggingface_hub import constants
        name = args[0] if args else kwargs.get("model_name")
        if (
            os.environ.get("UNSLOTH_NO_NETWORK_CHECK", "1").strip() == "0"
            or constants.HF_HUB_OFFLINE
            or not _on_disk(name, kwargs.get("cache_dir"))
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


def found_no_network():
    return bool(_FOUND)


@contextlib.contextmanager
def _offline():
    """HF_HUB_OFFLINE=1 for the length of a load, also for what read it at import."""
    from huggingface_hub import constants
    from huggingface_hub.utils import _http

    reset = getattr(_http, "reset_sessions", None) or getattr(_http, "close_session", lambda: None)
    names = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    hub = sys.modules.get("transformers.utils.hub")
    flags = [(constants, "HF_HUB_OFFLINE"), (hub, "_is_offline_mode"), (hub, "OFFLINE")]
    flags = [(owner, name, getattr(owner, name)) for owner, name in flags if hasattr(owner, name)]
    before = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, "1"))
    for owner, name, _ in flags:
        setattr(owner, name, True)
    _FOUND.append(1)
    reset()
    try:
        yield
    finally:
        _FOUND.pop()
        for owner, name, value in flags:
            setattr(owner, name, value)
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        reset()


def loads_without_network(load):
    @functools.wraps(load)
    def wrapper(*args, **kwargs):
        if not no_network_but_on_disk(args, kwargs):
            return load(*args, **kwargs)
        with _offline():
            return load(*args, **kwargs)

    return wrapper
