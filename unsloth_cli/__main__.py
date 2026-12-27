# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""If unsloth.exe is blocked"""

import sys

if __name__ == "__main__":
    sys.argv[0] = "unsloth"

    import unsloth_cli

    unsloth_cli._prepare_entry_point()
    sys.exit(unsloth_cli.app(prog_name = "unsloth"))
