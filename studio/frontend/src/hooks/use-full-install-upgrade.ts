// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import { useIsAccountOwner } from "@/features/auth/account-session";
import { isPortableDesktop, isTauri } from "@/lib/api-base";
import {
  type TauriRepairController,
  canUpgradeForVideo,
  canUpgradeToFullInstall,
  useTauriRepairController,
} from "./tauri-repair-context";

const BY_COMMAND: TauriRepairController = {
  repairInstall: () => Promise.resolve(),
  upgradeToFull: () => Promise.resolve(),
  isExternalServer: false,
};

/** The desktop app upgrades by itself, except a portable one; in the web app the owner of the computer runs a command. */
function useUpgradeController(): TauriRepairController | null {
  const repair = useTauriRepairController();
  const isOwner = useIsAccountOwner();
  if (isPortableDesktop) return null;
  if (isTauri) return repair;
  return isOwner ? BY_COMMAND : null;
}

export function useFullInstallOffered(): boolean {
  const controller = useUpgradeController();
  // A hint says why the full install would not help, or that a portable build cannot have it.
  const refused = usePlatformStore((s) => s.chatOnlyReason === "no_torch" && s.chatOnlyHint !== null);
  return controller !== null && !controller.isExternalServer && !refused;
}

export function useFullInstallUpgrade(): TauriRepairController | null {
  const repair = useUpgradeController();
  const chatOnlyReason = usePlatformStore((s) => s.chatOnlyReason);
  const chatOnlyHint = usePlatformStore((s) => s.chatOnlyHint);
  const verdictMeasured = usePlatformStore(
    (s) => s.isChatOnly() && !s.capabilitiesUnknown(),
  );
  return canUpgradeToFullInstall(chatOnlyReason, chatOnlyHint, verdictMeasured, repair)
    ? repair
    : null;
}

/** Models that need PyTorch are listed only where the question can open; before the verdict, the click measures first. */
export function usePyTorchCanBeAdded(): boolean {
  const offered = useFullInstallOffered();
  const capabilitiesUnknown = usePlatformStore((s) => s.capabilitiesUnknown());
  const bringsVideo = useFullInstallBringsVideo() !== null;
  return bringsVideo || (offered && capabilitiesUnknown);
}

/** A training-only blocker must not hide Video's full install. */
export function useFullInstallBringsVideo(): TauriRepairController | null {
  const repair = useUpgradeController();
  const chatOnlyReason = usePlatformStore((s) => s.chatOnlyReason);
  const chatOnlyHint = usePlatformStore((s) => s.chatOnlyHint);
  const deviceType = usePlatformStore((s) => s.deviceType);
  const cpuTraining = usePlatformStore((s) => s.cpuTraining);
  const verdictMeasured = usePlatformStore(
    (s) => s.isChatOnly() && !s.capabilitiesUnknown(),
  );
  return canUpgradeForVideo(chatOnlyReason, chatOnlyHint, verdictMeasured, repair, {
    deviceType,
    cpuTraining,
  })
    ? repair
    : null;
}
