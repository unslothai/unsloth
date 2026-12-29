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
      backupStatus("").then((next) => {
        setStatus(next);
        if (next.state === "idle" || next.state === "error") return refresh(next);
      }).catch(() => undefined);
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
    attempt(() => {
      if (target.action === "delete") return deleteBackup(target.name, fallback);
      setStatus({ state: "checking", progress: 0, error: null });
      return restoreBackup(target.name, fallback);
    });

  const locked = busy || working;
  const percent = Math.round((status.progress ?? 0) * 100);
  const problem = status.error ?? settings.last_error;
  const restored = list.last_restore;
  const deleting = pending?.action === "delete";
  const restoreLabel = t("settings.data.backup.restore");
  const deleteLabel = t("common.delete");
  const button = { size: "sm", variant: "outline", disabled: locked } as const;
  const automatic = t("settings.data.backup.automatic");

  const selectRow = (
    label: string,
    description: string,
    value: string | number,
    options: [string | number, string | number][],
    change: (next: string) => void,
  ) => (
    <SettingsRow label={label} description={description}>
      <Select value={String(value)} disabled={locked} onValueChange={change}>
        <SelectTrigger size="sm" aria-label={label}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end">
          {options.map(([id, text]) => (
            <SelectItem key={id} value={String(id)}>{text}</SelectItem>
          ))}
        </SelectContent>
      </Select>
    </SettingsRow>
  );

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
              {...button}
              variant="ghost"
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
        <p className={restored.ok ? "py-2 text-xs text-muted-foreground" : "py-2 text-xs text-destructive"}>
          {restored.ok
            ? t("settings.data.backup.restored", {
                name: restored.name ?? "",
                folder: restored.previous_data ?? "",
              })
            : restored.error}
          {restored.warning ? (
            <span role="alert" className="mt-1 block break-words text-destructive">
              {restored.warning}
            </span>
          ) : null}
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
          {...button}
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
      {selectRow(
        t("settings.data.backup.schedule"),
        t("settings.data.backup.scheduleDescription"),
        settings.enabled ? settings.interval_hours : "off",
        [
          ["off", t("settings.data.backup.off")],
          [24, t("settings.data.backup.daily")],
          [72, t("settings.data.backup.every3Days")],
          [168, t("settings.data.backup.weekly")],
        ],
        (next) => void save(
          next === "off" ? { enabled: false } : { enabled: true, interval_hours: Number(next) },
        ),
      )}
      {settings.enabled && selectRow(
        t("settings.data.backup.keep"),
        t("settings.data.backup.keepDescription"),
        settings.keep,
        [...new Set([3, 7, 14, 30, settings.keep])].sort((a, b) => a - b).map((n) => [n, n]),
        (next) => void save({ keep: Number(next) }),
      )}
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
          {settings.folder !== settings.default_folder && (
            <Button {...button} onClick={() => void save({ folder: null })}>
              {t("settings.resources.storage.resetAction")}
            </Button>
          )}
          <Button {...button} onClick={() => setChoosingFolder(true)}>
            {t("settings.resources.storage.changeAction")}
          </Button>
        </div>
      </SettingsRow>
      <SettingsRow
        label={t("settings.data.backup.list")}
        description={t("settings.data.backup.listDescription")}
      >
        <Button {...button} onClick={() => void attempt()}>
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
                    className={backup.problem ? "text-xs text-destructive" : "text-xs text-muted-foreground"}
                  >
                    {backup.problem ?? [formatBytes(backup.size_bytes), backup.automatic && automatic]
                      .filter(Boolean).join(" · ")}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <Button
                    {...button}
                    disabled={locked || !backup.restorable}
                    aria-label={`${restoreLabel}: ${made}`}
                    onClick={() => setPending({ action: "restore", name: backup.name })}
                  >
                    {restoreLabel}
                  </Button>
                  <Button
                    {...button}
                    variant="ghost"
                    aria-label={`${deleteLabel}: ${made}`}
                    onClick={() => setPending({ action: "delete", name: backup.name })}
                  >
                    {deleteLabel}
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
              {deleting ? t("settings.data.backup.deleteTitle") : t("settings.data.backup.restoreTitle")}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {deleting
                ? t("settings.data.backup.deleteDescription")
                : t("settings.data.backup.restoreDescription")}
              <span className="mt-2 block break-all">{pending?.name}</span>
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant={deleting ? "destructive" : "default"}
              onClick={() => pending && void confirm(pending)}
            >
              {deleting ? deleteLabel : restoreLabel}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </SettingsSection>
  );
}
