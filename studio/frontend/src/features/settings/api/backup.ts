// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { settingsRequest } from "./request";

export type BackupSettings = {
  enabled: boolean;
  interval_hours: number;
  keep: number;
  folder: string;
  default_folder: string;
  include_media: boolean;
  last_error: string | null;
};

export type BackupItem = {
  name: string;
  size_bytes: number;
  created_at: string;
  automatic: boolean;
  restorable: boolean;
  problem: string | null;
};

export type BackupList = {
  backups: BackupItem[];
  folder_error?: string;
  pending_restore: string | null;
  last_restore: {
    name: string | null;
    finished_at: string;
    ok: boolean;
    error: string | null;
    warning?: string | null;
    previous_data: string | null;
  } | null;
};

export type BackupStatus = {
  state: "idle" | "backing_up" | "checking" | "error";
  progress: number | null;
  error: string | null;
};

const PATH = "/api/backup";
const item = (name: string) => `${PATH}/${encodeURIComponent(name)}`;

export const loadBackupSettings = (fallback: string) =>
  settingsRequest<BackupSettings>(`${PATH}/settings`, fallback);

export const saveBackupSettings = (
  changes: Partial<Omit<BackupSettings, "folder">> & { folder?: string | null },
  fallback: string,
) =>
  settingsRequest<BackupSettings>(`${PATH}/settings`, fallback, {
    method: "PUT",
    body: changes,
  });

export const listBackups = (fallback: string) =>
  settingsRequest<BackupList>(PATH, fallback);

export const backupStatus = (fallback: string) =>
  settingsRequest<BackupStatus>(`${PATH}/status`, fallback);

export const startBackup = (fallback: string) =>
  settingsRequest<void>(PATH, fallback, { method: "POST" });

export const deleteBackup = (name: string, fallback: string) =>
  settingsRequest<void>(item(name), fallback, { method: "DELETE" });

export const restoreBackup = (name: string, fallback: string) =>
  settingsRequest<void>(`${item(name)}/restore`, fallback, { method: "POST" });

export const cancelRestore = (fallback: string) =>
  settingsRequest<void>(`${PATH}/pending-restore`, fallback, { method: "DELETE" });
