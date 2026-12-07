// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import {
  COMBINED_EXPORT_FORMATS_LIST,
  type ConvExportFormat,
  EXPORT_FORMATS_LIST,
  type ProjectRecord,
  exportThreads,
  listStoredChatThreads,
} from "@/features/chat";
import { listChatProjects } from "@/features/chat/api/chat-api";
import type { ThreadRecord } from "@/features/chat/types";
import { useT } from "@/i18n";
import { isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { MessageCircleIcon } from "@/lib/hugeicons-derived";
import { ProjectIcon } from "@/lib/project-icon";
import { ArchiveIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useId, useMemo, useState } from "react";
import { ItemRow, allOf } from "./import-review-dialog";

const DAY_MS = 24 * 60 * 60 * 1000;
const RANGES = {
  all: null,
  week: 7 * DAY_MS,
  month: 30 * DAY_MS,
  year: 365 * DAY_MS,
} as const;
type Range = keyof typeof RANGES;

// Recents have no project; "" keys them in the selection.
const RECENTS = "";

const projectKey = (thread: ThreadRecord) => thread.projectId ?? RECENTS;

/** "Select items to export": projects, archived chats, a time range and a format, then one download. */
export function ExportSelectDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const t = useT();
  const rangeId = useId();
  const formatId = useId();
  const mergedId = useId();
  const [threads, setThreads] = useState<ThreadRecord[] | null>(null);
  const [projects, setProjects] = useState<ProjectRecord[]>([]);
  const [excluded, setExcluded] = useState<Set<string>>(new Set());
  const [archived, setArchived] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [range, setRange] = useState<Range>("all");
  const [format, setFormat] = useState<ConvExportFormat>("markdown");
  const [merged, setMerged] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setThreads(null);
    setError(null);
    Promise.all([
      listStoredChatThreads({ includeArchived: true }),
      listChatProjects({ includeArchived: true }).catch(() => []),
    ]).then(
      ([listed, projectList]) => {
        if (cancelled) return;
        setThreads(listed);
        setProjects(projectList);
      },
      (reason: unknown) => {
        if (!cancelled)
          setError(reason instanceof Error ? reason.message : String(reason));
      },
    );
    return () => {
      cancelled = true;
    };
  }, [open]);

  const groups = useMemo(() => {
    const counts = new Map<string, number>();
    for (const thread of threads ?? []) {
      if (thread.archived && !archived) continue;
      counts.set(projectKey(thread), (counts.get(projectKey(thread)) ?? 0) + 1);
    }
    const names = new Map(projects.map((p) => [p.id, p.name]));
    return [...counts.entries()]
      .map(([key, chats]) => ({
        key,
        chats,
        name: key === RECENTS ? null : (names.get(key) ?? key),
      }))
      .sort((a, b) =>
        a.name === null
          ? -1
          : b.name === null
            ? 1
            : a.name.localeCompare(b.name),
      );
  }, [threads, projects, archived]);

  const archivedCount = (threads ?? []).filter((t) => t.archived).length;
  const since = RANGES[range] === null ? null : Date.now() - RANGES[range];
  const chosen = (threads ?? []).filter(
    (thread) =>
      (archived || !thread.archived) &&
      !excluded.has(projectKey(thread)) &&
      (since === null || (thread.updatedAt ?? thread.createdAt) >= since),
  );
  const canMerge = COMBINED_EXPORT_FORMATS_LIST.some((f) => f.fmt === format);

  const toggleProject = (key: string, on: boolean) =>
    setExcluded((prev) => {
      const next = new Set(prev);
      if (on) next.delete(key);
      else next.add(key);
      return next;
    });

  const confirm = async () => {
    setBusy(true);
    setError(null);
    try {
      await exportThreads(
        [...new Set(chosen.map((thread) => thread.id))],
        format,
        merged && canMerge,
        "unsloth-chats",
      );
      onOpenChange(false);
    } catch (reason) {
      if (!isDownloadCancelled(reason)) {
        toast.error(t("settings.data.exportFailed"));
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!busy) onOpenChange(next);
      }}
    >
      <DialogContent
        className="gap-5 p-7 sm:max-w-[calc(620px*var(--ui-space-scale,1))]"
        showCloseButton={!busy}
      >
        <DialogHeader>
          <DialogTitle>{t("settings.importExport.exportTitle")}</DialogTitle>
          <DialogDescription>
            {t("settings.importExport.exportDescription")}
          </DialogDescription>
        </DialogHeader>
        {threads === null && !error ? (
          <div className="flex items-center justify-center py-10">
            <Spinner className="size-5" />
          </div>
        ) : (
          <>
            <fieldset
              disabled={busy}
              className="max-h-[50vh] min-w-0 overflow-y-auto rounded-xl bg-muted/50 py-1"
            >
              <ItemRow
                icon={
                  <HugeiconsIcon
                    icon={ProjectIcon}
                    strokeWidth={1.75}
                    className="size-5"
                  />
                }
                title={t("settings.importExport.projects", {
                  count: groups.filter((g) => g.name !== null).length,
                })}
                detail={t("settings.importExport.exportProjectsDetail")}
                checked={allOf(groups.map((g) => !excluded.has(g.key)))}
                disabled={groups.length === 0}
                onChecked={(on) =>
                  setExcluded(
                    on ? new Set() : new Set(groups.map((g) => g.key)),
                  )
                }
                expanded={expanded}
                onToggleExpanded={() => setExpanded((v) => !v)}
              >
                {groups.map((group) => (
                  <ItemRow
                    key={group.key}
                    tile={true}
                    icon={
                      <HugeiconsIcon
                        icon={
                          group.name === null ? MessageCircleIcon : ProjectIcon
                        }
                        strokeWidth={1.75}
                        className="size-5"
                      />
                    }
                    title={group.name ?? t("settings.importExport.recents")}
                    detail={
                      group.chats === 1
                        ? t("settings.importExport.chatCountOne")
                        : t("settings.importExport.chatCount", {
                            count: group.chats,
                          })
                    }
                    checked={!excluded.has(group.key)}
                    onChecked={(on) => toggleProject(group.key, on)}
                  />
                ))}
              </ItemRow>
              <ItemRow
                icon={
                  <HugeiconsIcon
                    icon={ArchiveIcon}
                    strokeWidth={1.75}
                    className="size-5"
                  />
                }
                title={t("settings.importExport.exportArchived", {
                  count: archivedCount,
                })}
                detail={t("settings.importExport.exportArchivedDetail")}
                checked={archived}
                disabled={archivedCount === 0}
                onChecked={setArchived}
              />
            </fieldset>
            <div className="grid grid-cols-2 gap-3">
              <div className="flex min-w-0 flex-col gap-1.5">
                <label
                  htmlFor={rangeId}
                  className="text-xs text-muted-foreground"
                >
                  {t("settings.importExport.exportRange")}
                </label>
                <Select
                  value={range}
                  onValueChange={(value) => setRange(value as Range)}
                  disabled={busy}
                >
                  <SelectTrigger id={rangeId} className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {(Object.keys(RANGES) as Range[]).map((key) => (
                      <SelectItem key={key} value={key}>
                        {t(`settings.importExport.exportRange_${key}`)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="flex min-w-0 flex-col gap-1.5">
                <label
                  htmlFor={formatId}
                  className="text-xs text-muted-foreground"
                >
                  {t("settings.importExport.exportFormat")}
                </label>
                <Select
                  value={format}
                  onValueChange={(value) =>
                    setFormat(value as ConvExportFormat)
                  }
                  disabled={busy}
                >
                  <SelectTrigger id={formatId} className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {EXPORT_FORMATS_LIST.map(({ fmt, label }) => (
                      <SelectItem key={fmt} value={fmt}>
                        {label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>
            <div className="flex items-center gap-2.5">
              <Checkbox
                id={mergedId}
                checked={merged && canMerge}
                disabled={busy || !canMerge}
                onCheckedChange={(on) => setMerged(on === true)}
              />
              <label
                htmlFor={mergedId}
                className="text-sm text-foreground aria-disabled:text-muted-foreground"
                aria-disabled={!canMerge}
              >
                {t("settings.importExport.exportMerged")}
              </label>
            </div>
          </>
        )}
        {error && <p className="text-sm text-destructive">{error}</p>}
        <DialogFooter className="items-center">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={busy}
            onClick={() => onOpenChange(false)}
          >
            {t("common.cancel")}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={busy || threads === null || chosen.length === 0}
            onClick={() => void confirm()}
          >
            {busy && <Spinner className="size-3.5 mr-1.5" />}
            {chosen.length === 1
              ? t("settings.importExport.exportOne")
              : t("settings.importExport.exportCount", {
                  count: chosen.length,
                })}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
