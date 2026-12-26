// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const GIB = 1024 ** 3;

export type VideoCpuRamCheck = {
  status: "below" | "ok" | "unknown";
  hostGib: number | null;
  minGib: number;
};

export function videoCpuRamCheck(
  hostRamBytes: number | null | undefined,
  minRamBytes: number,
): VideoCpuRamCheck {
  const minGib = Math.round(minRamBytes / GIB);
  if (
    typeof hostRamBytes !== "number" ||
    !Number.isFinite(hostRamBytes) ||
    hostRamBytes <= 0
  ) {
    return { status: "unknown", hostGib: null, minGib };
  }
  const hostGib = Math.round(hostRamBytes / GIB);
  // 5% slack: 32 GB reads as ~31.3 GiB.
  const status = hostRamBytes >= minRamBytes * 0.95 ? "ok" : "below";
  return { status, hostGib, minGib };
}

export function videoCpuToggleNeedsConfirm(next: boolean): boolean {
  return next;
}
