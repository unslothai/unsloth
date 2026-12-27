# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`python -I -m unsloth_cli`: the CLI where AppLocker, WDAC or Smart App Control deny the unsigned `unsloth.exe`
(https://github.com/unslothai/unsloth/issues/8490).

-I keeps a local `unsloth_cli` folder off sys.path. But -I implies -s, which hides a `pip install --user` copy:

    python -X utf8 -c "import sys, os; sys.path[:1] = [x for x in sys.path[:1] if getattr(sys.flags, 'safe_path', False) or x not in ('', os.getcwd())]; sys.argv[0] = 'unsloth'; from unsloth_cli import app; sys.exit(app())" studio -p 8888
"""

import sys

if __name__ == "__main__":
    sys.argv[0] = "unsloth"

    import unsloth_cli

    unsloth_cli._prepare_entry_point()
    sys.exit(unsloth_cli.app(prog_name = "unsloth"))
