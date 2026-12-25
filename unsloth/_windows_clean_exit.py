# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows, PyTorch 2.9 to 2.11: Python crashed with 0xC0000005 while it closed, in about one of seven runs that had
trained with torch.compile. The place is the callback of one guard option, which PyTorch 2.12 turned off again."""

import importlib.util
import re
import sys

CONFIG = "torch._dynamo.config"
OPTION = "use_recursive_dict_tags_for_guards"


def turn_option_off(config):
    version = re.match(r"(\d+)\.(\d+)", str(getattr(sys.modules.get("torch"), "__version__", "")))
    if version is None or not (2, 9) <= (int(version[1]), int(version[2])) <= (2, 11):
        return
    if getattr(config, OPTION, False) is True:
        setattr(config, OPTION, False)


class _Loader:
    def __init__(self, loader):
        self.loader = loader

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        # Hand the module back first: neither pickle nor copy can take this class.
        module.__spec__.loader = module.__loader__ = self.loader
        self.loader.exec_module(module)
        turn_option_off(module)


class _Finder:
    """Waits for the first torch.compile: importing the options here would load most of the compiler."""

    _unsloth_clean_exit = True

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        if name != CONFIG or self not in sys.meta_path:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec.loader)
        return spec


def install():
    """Safe to call again, also from a second copy of this file. Loads nothing."""
    if sys.platform != "win32":
        return False
    config = sys.modules.get(CONFIG)
    if config is not None:
        turn_option_off(config)
    elif not any(getattr(finder, "_unsloth_clean_exit", False) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    return True
