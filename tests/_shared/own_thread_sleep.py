# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
import time


def own_thread_sleep(fake):
    """`fake` for sleeps on the thread that calls this; others get the real `time.sleep`, since patching it is process-wide."""
    real, owner = time.sleep, threading.get_ident()

    def sleep(seconds):
        return (fake if threading.get_ident() == owner else real)(seconds)

    return sleep
