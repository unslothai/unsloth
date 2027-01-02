// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

interface PlatformStub {
  deviceType: string | null;
  fetched: boolean;
  cpuTrainingHost: boolean;
}

let state: PlatformStub = { deviceType: null, fetched: true, cpuTrainingHost: false };

export const usePlatformStore = {
  getState: () => ({
    ...state,
    isCpuTrainingHost: () => state.cpuTrainingHost,
    capabilitiesUnknown: () => !state.fetched,
  }),
  setState: (next: Partial<PlatformStub>) => {
    state = { ...state, ...next };
  },
};

export async function fetchDeviceType(_options?: { force?: boolean }): Promise<void> {}

export function refreshDeviceTypeAfterSystemInfo(): void {}
