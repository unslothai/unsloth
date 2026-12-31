# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""pytest 9.2 drops xdist 3.8 @group ids."""

from __future__ import annotations

from typing import Any


def xdist_tags_node_ids(config: Any = None) -> bool:
    for plugin in config.pluginmanager.get_plugins() if config is not None else ():
        if type(plugin).__name__ == "WorkerInteractor":
            return not hasattr(type(plugin), "_group_name")
    try:
        from xdist.remote import WorkerInteractor
    except Exception:
        return True
    return not hasattr(WorkerInteractor, "_group_name")


def ungrouped(config: Any, items: list) -> list[str]:
    if not getattr(config.option, "loadgroup", False) or not hasattr(config, "workerinput"):
        return []
    if not xdist_tags_node_ids(config):
        return []
    return [
        item.nodeid
        for item in items
        if item.get_closest_marker("xdist_group") and "@" not in item.nodeid
    ]


def check(config: Any, items: list) -> None:
    lost = set(ungrouped(config, items))
    if not lost:
        return
    import pytest

    message = (
        "--dist loadgroup did not tag this xdist_group test, so its group can run on different workers. This "
        "pytest / pytest-xdist pair drops the group suffix; keep pytest below the release that breaks it (CI pins "
        "pytest<9.2)."
    )

    def _fail(*args, **kwargs):
        pytest.fail(message, pytrace = False)

    for item in items:
        if item.nodeid in lost:
            item.runtest = _fail
