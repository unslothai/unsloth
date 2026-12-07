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
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useEffect, useRef, useState } from "react";
import {
  EXTERNAL_IMPORT_LABELS,
  type ExternalImportProject,
  type ExternalImportSource,
  loadExternalImportProjects,
} from "../api/external-import";

/**
 * Pick which of a source's projects come in. "import" runs the import with that choice;
 * "customize" only saves it for the next import and sync, one source at a time.
 */
export function ImportReviewDialog({
  mode,
  sources,
  excludedBySource,
  open,
  onOpenChange,
  onConfirm,
}: {
  mode: "import" | "customize";
  sources: ExternalImportSource[];
  excludedBySource: Partial<Record<ExternalImportSource, string[]>>;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onConfirm: (
    source: ExternalImportSource,
    excluded: string[],
  ) => Promise<void>;
}) {
  const t = useT();
  const [source, setSource] = useState<ExternalImportSource | undefined>(
    sources[0],
  );
  const [projects, setProjects] = useState<ExternalImportProject[] | null>(
    null,
  );
  const [excluded, setExcluded] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Callers pass fresh arrays each render; keyed on content so the list loads once per open.
  const sourcesKey = sources.join(",");
  const excludedRef = useRef(excludedBySource);
  excludedRef.current = excludedBySource;

  useEffect(() => {
    if (!open) return;
    const listed = sourcesKey
      .split(",")
      .filter(Boolean) as ExternalImportSource[];
    setSource((current) =>
      current && listed.includes(current) ? current : listed[0],
    );
  }, [open, sourcesKey]);

  useEffect(() => {
    if (!(open && source)) return;
    let cancelled = false;
    setProjects(null);
    setError(null);
    setExcluded(new Set(excludedRef.current[source] ?? []));
    loadExternalImportProjects(source).then(
      (found) => {
        if (!cancelled) setProjects(found);
      },
      (err: unknown) => {
        if (!cancelled)
          setError(err instanceof Error ? err.message : String(err));
      },
    );
    return () => {
      cancelled = true;
    };
  }, [open, source]);

  const listed = projects ?? [];
  const selected = listed.filter((p) => !excluded.has(p.key));
  const selectedChats = selected.reduce((sum, p) => sum + p.chats, 0);
  const allSelected = listed.length > 0 && selected.length === listed.length;
  const label = source ? EXTERNAL_IMPORT_LABELS[source] : "";

  const toggle = (key: string, on: boolean) =>
    setExcluded((current) => {
      const next = new Set(current);
      if (on) next.delete(key);
      else next.add(key);
      return next;
    });

  const confirm = async () => {
    if (!source) return;
    setBusy(true);
    setError(null);
    try {
      await onConfirm(source, [...excluded]);
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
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
      <DialogContent className="max-w-lg" showCloseButton={!busy}>
        <DialogHeader>
          <DialogTitle>
            {mode === "import"
              ? t("settings.importExport.reviewTitle", { source: label })
              : t("settings.importExport.customizeTitle")}
          </DialogTitle>
          <DialogDescription>
            {mode === "import"
              ? t("settings.importExport.reviewDescription")
              : t("settings.importExport.customizeDescription")}
          </DialogDescription>
        </DialogHeader>
        {sources.length > 1 && (
          <div className="flex flex-wrap gap-1.5">
            {sources.map((key) => (
              <Button
                key={key}
                type="button"
                size="sm"
                variant={key === source ? "default" : "outline"}
                disabled={busy}
                onClick={() => setSource(key)}
              >
                {EXTERNAL_IMPORT_LABELS[key]}
              </Button>
            ))}
          </div>
        )}
        {projects === null && !error ? (
          <div className="flex items-center justify-center py-8">
            <Spinner className="size-5" />
          </div>
        ) : listed.length === 0 && !error ? (
          <p className="py-4 text-sm text-muted-foreground">
            {t("settings.importExport.nothingFound", { source: label })}
          </p>
        ) : (
          <fieldset disabled={busy} className="flex min-w-0 flex-col">
            <div className="flex items-center gap-3 border-b border-border/60 px-1 pb-2 text-sm font-medium">
              <Checkbox
                id="import-review-all"
                checked={
                  allSelected
                    ? true
                    : selected.length > 0
                      ? "indeterminate"
                      : false
                }
                onCheckedChange={(on) =>
                  setExcluded(
                    on === true ? new Set() : new Set(listed.map((p) => p.key)),
                  )
                }
              />
              <label htmlFor="import-review-all" className="flex-1">
                {t("settings.importExport.allProjects")}
              </label>
              <span className="text-xs font-normal text-muted-foreground">
                {t("settings.importExport.chatCount", { count: selectedChats })}
              </span>
            </div>
            <div className="max-h-72 overflow-y-auto py-1">
              {listed.map((project, index) => (
                <div
                  key={project.key}
                  className={cn(
                    "flex items-center gap-3 rounded-md px-1 py-1.5 text-sm hover:bg-muted/60",
                    excluded.has(project.key) && "text-muted-foreground",
                  )}
                >
                  <Checkbox
                    id={`import-review-${index}`}
                    checked={!excluded.has(project.key)}
                    onCheckedChange={(on) => toggle(project.key, on === true)}
                  />
                  <label
                    htmlFor={`import-review-${index}`}
                    className="min-w-0 flex-1 truncate"
                  >
                    {project.key
                      ? project.name
                      : t("settings.importExport.recents")}
                  </label>
                  <span className="shrink-0 text-xs text-muted-foreground">
                    {t("settings.importExport.chatCount", {
                      count: project.chats,
                    })}
                  </span>
                </div>
              ))}
            </div>
          </fieldset>
        )}
        {error && <p className="text-sm text-destructive">{error}</p>}
        <DialogFooter>
          <Button
            type="button"
            variant="outline"
            disabled={busy}
            onClick={() => onOpenChange(false)}
          >
            {t("common.cancel")}
          </Button>
          <Button
            type="button"
            disabled={
              busy ||
              projects === null ||
              (mode === "import" && selected.length === 0)
            }
            onClick={() => void confirm()}
          >
            {busy && <Spinner className="mr-1.5 size-3.5" />}
            {mode === "import"
              ? busy
                ? t("settings.chat.importingAction")
                : t("settings.importExport.importSelected", {
                    count: selectedChats,
                  })
              : t("settings.importExport.saveSelection")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
