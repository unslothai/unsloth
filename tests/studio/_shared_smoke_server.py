# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Serves the smoke pages from one Vite dev server until terminated, for drivers given a base URL."""

import argparse
import sys

from _playwright_robust import start_vite, stop_process


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type = int, required = True)
    server = start_vite(parser.parse_args().port)
    try:
        return server.wait()
    finally:
        print("\n".join(getattr(server, "vite_tail", [])), flush = True)
        stop_process(server)


if __name__ == "__main__":
    sys.exit(main())
