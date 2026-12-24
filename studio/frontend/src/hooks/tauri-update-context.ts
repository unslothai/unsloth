// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNotificationGate } from "@/hooks/use-notification-frequency";
import type { TauriUpdateController } from "@/hooks/use-tauri-update";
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
  // Failures always show; only the offer follows the notification frequency.
  const due = useNotificationGate("unsloth", offered);
  const cardOpen = failed || due || (offered && reopened);
  return {
    ...update,
    updating,
    cardOpen,
  };
}

export const TauriUpdateContext = createContext<DesktopUpdate | null>(null);

export function useTauriUpdateController(): DesktopUpdate | null {
  return useContext(TauriUpdateContext);
}
