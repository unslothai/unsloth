// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";

/** A denied folder looks like an empty one, so the row must say which and where to fix it. */

export type ScanFolderStatus =
  | "ok"
  | "permission_denied"
  | "missing"
  | "unreadable"
  | "partial"
  | "slow";

export interface ScanFolderStatusCopy {
  title: string;
  hint: string;
}

function hostPlatform(userAgent: string): "mac" | "windows" | "other" {
  if (/Mac|iPhone|iPad/i.test(userAgent)) return "mac";
  if (/Win/i.test(userAgent)) return "windows";
  return "other";
}

function permissionHint(userAgent: string): string {
  switch (hostPlatform(userAgent)) {
    case "mac":
      return translate("composerModelPicker.folderStatus.permissionMac");
    case "windows":
      return translate("composerModelPicker.folderStatus.permissionWindows");
    default:
      return translate("composerModelPicker.folderStatus.permission");
  }
}

export function scanFolderStatusCopy(
  status: ScanFolderStatus | undefined,
  userAgent: string = typeof navigator === "undefined" ? "" : navigator.userAgent,
): ScanFolderStatusCopy | null {
  switch (status) {
    case "permission_denied":
      return {
        title: translate("composerModelPicker.folderStatus.denied"),
        hint: permissionHint(userAgent),
      };
    case "partial":
      return {
        title: translate("composerModelPicker.folderStatus.partial"),
        hint: permissionHint(userAgent),
      };
    case "missing":
      return {
        title: translate("composerModelPicker.folderStatus.missing"),
        hint: translate("composerModelPicker.folderStatus.missingHint"),
      };
    case "unreadable":
      return {
        title: translate("composerModelPicker.folderStatus.unreadable"),
        hint: translate("composerModelPicker.folderStatus.unreadableHint"),
      };
    case "slow":
      return {
        title: translate("composerModelPicker.folderStatus.slow"),
        hint: translate("composerModelPicker.folderStatus.slowHint"),
      };
    default:
      return null;
  }
}
