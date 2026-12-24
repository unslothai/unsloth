# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""pytest plugin (`-p libyaml_safe_load`): `yaml.safe_load` parses with libyaml.

The workflow guards parse every workflow many times; the pure Python loader takes most of their time.
"""

import yaml

# `yaml.safe_load` looks the class up in the module on each call.
yaml.SafeLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
