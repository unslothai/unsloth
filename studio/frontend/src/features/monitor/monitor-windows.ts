// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Keep window defaults independent of the monitor and chat import graphs.
export const MONITOR_WINDOWS_MS = [60_000, 300_000, 900_000] as const;
export const RETAIN_MS = MONITOR_WINDOWS_MS[MONITOR_WINDOWS_MS.length - 1];
