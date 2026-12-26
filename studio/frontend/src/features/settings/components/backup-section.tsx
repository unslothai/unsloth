// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { formatBytes } from "@/features/hub";
import { FolderBrowser } from "@/features/model-picker";
import { useLocale, useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { toast } from "@/lib/toast";
import { type ReactElement, useCallback, useEffect, useState } from "react";
import {
  type BackupList,
  type BackupSettings,
  type BackupStatus,
  backupStatus,
  cancelRestore,
  deleteBackup,
  listBackups,
  loadBackupSettings,
  restoreBackup,
  saveBackupSettings,
  startBackup,
} from "../api/backup";
import { relaunchToApplyGpuRendering } from "../api/gpu-rendering";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

const POLL_MS = 1000;
const KEEP_CHOICES = [3, 7, 14, 30];
const INTERVALS = {
  "24": "settings.data.backup.daily",
  "72": "settings.data.backup.every3Days",
  "168": "settings.data.backup.weekly",
} as const;

type Pending = { action: "restore" | "delete"; name: string };

export function BackupSection(): ReactElement | null {
  const t = useT();
  const locale = useLocale();
  const [settings, setSettings] = useState<BackupSettings | null>(null);
  const [list, setList] = useState<BackupList | null>(null);
  const [status, setStatus] = useState<BackupStatus | null>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const [choosingFolder, setChoosingFolder] = useState(false);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async (snapshot?: BackupStatus) => {
    const nextStatus = snapshot ?? await backupStatus("");
    const [nextSettings, nextList] = await Promise.all([
      loadBackupSettings(""),
      listBackups(""),
    ]);
    setSettings(nextSettings);
    setList(nextList);
    setStatus(nextStatus);
  }, []);

  useEffect(() => {
    refresh().catch(() => undefined);
  }, [refresh]);

  const working = status?.state === "backing_up" || status?.state === "checking";
  useEffect(() => {
    if (!working) return;
    const timer = window.setInterval(() => {
      backupStatus("").then(
        (next) => {
          setStatus(next);
          if (next.state === "idle" || next.state === "error") {
            refresh(next).catch(() => undefined);
          }
        },
        () => undefined,
      );
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [working, refresh]);

  if (!settings || !list || !status) return null;

  const attempt = async (action?: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await (action ? action() : refresh());
    } catch (error) {
      toast.error(t("settings.data.backup.actionError"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      if (action) await refresh().catch(() => undefined);
      setBusy(false);
    }
  };
  const fallback = t("common.error");
  const save = (changes: Parameters<typeof saveBackupSettings>[0]) =>
    attempt(async () => setSettings(await saveBackupSettings(changes, fallback)));
  const confirm = (target: Pending) =>
    attempt(async () => {
      if (target.action === "delete") {
        await deleteBackup(target.name, fallback);
        return;
      }
      setStatus({ state: "checking", progress: 0, error: null });
      await restoreBackup(target.name, fallback);
    });

  const locked = busy || working;
  const percent = Math.round((status.progress ?? 0) * 100);
  const problem = status.error ?? settings.last_error;
  const restored = list.last_restore;

  return (
    <SettingsSection title={t("settings.data.backup.sectionTitle")}>
      {list.pending_restore ? (
        <output
          className="my-2 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border/60 px-4 py-3"
        >
          <span className="min-w-0 flex-1 text-sm text-foreground">
            {t("settings.data.backup.pending", { name: list.pending_restore })}
          </span>
          <div className="flex items-center gap-2">
            <Button
              variant="ghost"
              size="sm"
              disabled={locked}
              onClick={() => void attempt(() => cancelRestore(fallback))}
            >
              {t("settings.data.backup.cancelRestore")}
            </Button>
            {isTauri ? (
              <Button size="sm" disabled={locked} onClick={() => void relaunchToApplyGpuRendering()}>
                {t("settings.appearance.gpuRendering.restartNow")}
              </Button>
            ) : null}
          </div>
        </output>
      ) : restored ? (
        <p
          className={
            restored.ok ? "py-2 text-xs text-muted-foreground" : "py-2 text-xs text-destructive"
          }
        >
          {restored.ok
            ? t("settings.data.backup.restored", {
                name: restored.name ?? "",
                folder: restored.previous_data ?? "",
              })
            : restored.error}
        </p>
      ) : null}
      <SettingsRow
        label={t("settings.data.backup.make")}
        description={t("settings.data.backup.makeDescription")}
        hint={t("settings.data.backup.makeHint")}
        below={
          problem && !working ? (
            <span role="alert" className="max-w-sm text-right text-xs text-destructive">
              {problem}
            </span>
          ) : null
        }
      >
        <Button
          variant="outline"
          size="sm"
          disabled={locked}
          onClick={() =>
            void attempt(async () => {
              await startBackup(fallback);
              setStatus({ state: "backing_up", progress: 0, error: null });
            })
          }
        >
          {status.state === "backing_up"
            ? t("settings.data.backup.running", { percent })
            : status.state === "checking"
              ? t("settings.data.backup.checking", { percent })
              : t("settings.data.backup.makeAction")}
        </Button>
      </SettingsRow>
      <SettingsRow
        label={t("settings.data.backup.schedule")}
        description={t("settings.data.backup.scheduleDescription")}
      >
        <Select
          value={settings.enabled ? String(settings.interval_hours) : "off"}
          disabled={locked}
          onValueChange={(next) =>
            void save(
              next === "off"
                ? { enabled: false }
                : { enabled: true, interval_hours: Number(next) },
            )
          }
        >
          <SelectTrigger size="sm" aria-label={t("settings.data.backup.schedule")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end">
            <SelectItem value="off">{t("settings.data.backup.off")}</SelectItem>
            {Object.entries(INTERVALS).map(([hours, key]) => (
              <SelectItem key={hours} value={hours}>
                {t(key)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </SettingsRow>
      {settings.enabled ? (
        <SettingsRow
          label={t("settings.data.backup.keep")}
          description={t("settings.data.backup.keepDescription")}
        >
          <Select
            value={String(settings.keep)}
            disabled={locked}
            onValueChange={(next) => void save({ keep: Number(next) })}
          >
            <SelectTrigger size="sm" aria-label={t("settings.data.backup.keep")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              {[...new Set([...KEEP_CHOICES, settings.keep])]
                .sort((a, b) => a - b)
                .map((count) => (
                  <SelectItem key={count} value={String(count)}>
                    {count}
                  </SelectItem>
                ))}
            </SelectContent>
          </Select>
        </SettingsRow>
      ) : null}
      <SettingsRow
        label={t("settings.data.backup.media")}
        description={t("settings.data.backup.mediaDescription")}
      >
        <Switch
          aria-label={t("settings.data.backup.media")}
          checked={settings.include_media}
          disabled={locked}
          onCheckedChange={(on) => void save({ include_media: on })}
        />
      </SettingsRow>
      <SettingsRow
        label={t("settings.data.backup.folder")}
        description={<span className="break-all">{settings.folder}</span>}
      >
        <div className="flex max-w-full items-center gap-2">
          {settings.folder === settings.default_folder ? null : (
            <Button
              variant="outline"
              size="sm"
              disabled={locked}
              onClick={() => void save({ folder: null })}
            >
              {t("settings.resources.storage.resetAction")}
            </Button>
          )}
          <Button
            variant="outline"
            size="sm"
            disabled={locked}
            onClick={() => setChoosingFolder(true)}
          >
            {t("settings.resources.storage.changeAction")}
          </Button>
        </div>
      </SettingsRow>
      <SettingsRow
        label={t("settings.data.backup.list")}
        description={t("settings.data.backup.listDescription")}
      >
        <Button variant="outline" size="sm" disabled={locked} onClick={() => void attempt()}>
          {t("settings.resources.storage.refreshAction")}
        </Button>
      </SettingsRow>
      {list.folder_error ? (
        <p role="alert" className="break-all pb-3 text-xs text-destructive">{list.folder_error}</p>
      ) : list.backups.length === 0 ? (
        <p className="pb-3 text-xs text-muted-foreground">{t("settings.data.backup.empty")}</p>
      ) : (
        <ul className="mb-3 max-h-72 divide-y divide-border/60 overflow-y-auto rounded-xl border border-border/60">
          {list.backups.map((backup) => {
            const made = new Date(backup.created_at).toLocaleString(locale, {
              dateStyle: "medium",
              timeStyle: "medium",
            });
            return (
              <li
                key={backup.name}
                className="flex min-h-12 flex-wrap items-center justify-between gap-x-4 gap-y-1 px-4 py-2"
              >
                <div className="flex min-w-0 flex-col">
                  <span className="truncate text-sm text-foreground" title={backup.name}>
                    {made}
                  </span>
                  <span
                    className={
                      backup.problem
                        ? "text-xs text-destructive"
                        : "text-xs text-muted-foreground"
                    }
                  >
                    {backup.problem ??
                      [
                        formatBytes(backup.size_bytes),
                        backup.automatic ? t("settings.data.backup.automatic") : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={locked || !backup.restorable}
                    aria-label={`${t("settings.data.backup.restore")}: ${made}`}
                    onClick={() => setPending({ action: "restore", name: backup.name })}
                  >
                    {t("settings.data.backup.restore")}
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={locked}
                    aria-label={`${t("common.delete")}: ${made}`}
                    onClick={() => setPending({ action: "delete", name: backup.name })}
                  >
                    {t("common.delete")}
                  </Button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
      <FolderBrowser
        open={choosingFolder}
        onOpenChange={setChoosingFolder}
        onSelect={(path) => void save({ folder: path })}
        initialPath={settings.folder}
        title={t("settings.data.backup.chooseFolder")}
        showModelHints={false}
      />
      <AlertDialog open={pending !== null} onOpenChange={(open) => !open && setPending(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {t(
                pending?.action === "delete"
                  ? "settings.data.backup.deleteTitle"
                  : "settings.data.backup.restoreTitle",
              )}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {t(
                pending?.action === "delete"
                  ? "settings.data.backup.deleteDescription"
                  : "settings.data.backup.restoreDescription",
              )}
              <span className="mt-2 block break-all">{pending?.name}</span>
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant={pending?.action === "delete" ? "destructive" : "default"}
              onClick={() => pending && void confirm(pending)}
            >
              {t(
                pending?.action === "delete" ? "common.delete" : "settings.data.backup.restore",
              )}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </SettingsSection>
  );
}
