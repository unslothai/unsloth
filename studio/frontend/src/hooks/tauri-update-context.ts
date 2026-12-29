// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNotificationGate } from "@/hooks/use-notification-frequency";
import type { TauriUpdateController } from "@/hooks/use-tauri-update";
import { isPortableDesktop } from "@/lib/api-base";
import { createContext, useContext } from "react";

export type DesktopUpdate = TauriUpdateController & {
  cardOpen: boolean;
  updating: boolean;
};

export function useDesktopUpdate(update: TauriUpdateController): DesktopUpdate {
  const { status, info, dismissed, reopened, lastFailure } = update;
  const updating =
    status === "updating-backend" ||
    status === "downloading" ||
    status === "installing";
  const failed = lastFailure !== null && !dismissed;
  const offered =
    status === "available" && !dismissed && !failed && info !== null;
  const due = useNotificationGate("unsloth", offered);
  const cardOpen = failed || due || (offered && reopened);
  return {
    ...update,
    updating,
    cardOpen,
  };
}

export const TauriUpdateContext = createContext<DesktopUpdate | null>(null);

/** Null in a portable build, which is not updated by the desktop app's own updater. */
export function useTauriUpdateController(): DesktopUpdate | null {
  const update = useContext(TauriUpdateContext);
  return isPortableDesktop ? null : update;
}
