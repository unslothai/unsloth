# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

_loaded = set()


def from_hub(auto_class, repo):
    """``from_pretrained`` that asks the Hub once per process, then reads the cache.

    Every load asks the Hub about files it already has. Past its request limit, huggingface_hub
    sleeps until the limit resets, so a random test waited up to 4 minutes.
    """
    key = (auto_class.__name__, repo)
    if key in _loaded:
        try:
            return auto_class.from_pretrained(repo, local_files_only = True)
        except OSError:
            pass  # a test replaced or emptied the cache
    loaded = auto_class.from_pretrained(repo)
    _loaded.add(key)
    return loaded
