# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


class BackupError(Exception):
    pass


class BackupBusy(BackupError):
    pass


class BackupNotFound(BackupError):
    pass


class BackupCancelled(Exception):
    pass
