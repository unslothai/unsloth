// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext } from "react";

export type TauriRepairController = {
  repairInstall: () => Promise<void>;
  /** Hide repair for external servers: startRepair switches screens before refusing them. */
  isExternalServer: boolean;
};

export const TauriRepairContext = createContext<TauriRepairController | null>(
  null,
);

export function useTauriRepairController(): TauriRepairController | null {
  return useContext(TauriRepairContext);
}

export function canUpgradeToFullInstall(
  chatOnlyReason: string | null,
  chatOnlyHint: string | null,
  verdictMeasured: boolean,
  repair: TauriRepairController | null,
): boolean {
  return (
    verdictMeasured &&
    chatOnlyReason === "no_torch" &&
    chatOnlyHint === null &&
    repair !== null &&
    !repair.isExternalServer
  );
}

export function canUpgradeForVideo(
  chatOnlyReason: string | null,
  chatOnlyHint: string | null,
  verdictMeasured: boolean,
  repair: TauriRepairController | null,
  host: { deviceType: string | null; cpuTraining: boolean },
): boolean {
  if (host.cpuTraining) return false;
  const hint = host.deviceType === "mac" ? null : chatOnlyHint;
  return canUpgradeToFullInstall(chatOnlyReason, hint, verdictMeasured, repair);
}
