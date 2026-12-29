// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext } from "react";

export type TauriRepairController = {
  /** Keeps a Chat only install Chat only. */
  repairInstall: () => Promise<void>;
  /** Adds PyTorch. `openAfter`: the page to open once the server is back. */
  upgradeToFull: (openAfter?: string) => Promise<void>;
  /** If true, hide repair: refuses after screen switch */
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

// The web app runs from the environment it would replace, so its dialog shows this command instead of a button.
// UNSLOTH_TORCH_UPGRADE: without it an existing install keeps the PyTorch line it was made with.
const FULL_INSTALL_UNIX = "curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_TORCH_UPGRADE=1 sh";
const FULL_INSTALL_WINDOWS =
  "$env:UNSLOTH_TORCH_UPGRADE='1'; irm https://unsloth.ai/install.ps1 | iex";

export function fullInstallCommand(deviceType: string): string {
  return deviceType === "windows" ? FULL_INSTALL_WINDOWS : FULL_INSTALL_UNIX;
}
