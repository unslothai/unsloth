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
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { usePdfExportDialogStore } from "../stores/pdf-export-dialog-store";
import {
  type PdfExportPrefs,
  type PdfMessageScope,
  pdfMessageKept,
  togglePickedRange,
  visiblePdfRows,
} from "../utils/pdf-export-options";

const SCOPE_LABELS: Record<PdfMessageScope, TranslationKey> = {
  all: "pdfExport.scopeAll",
  questions: "pdfExport.scopeQuestions",
  answers: "pdfExport.scopeAnswers",
  custom: "pdfExport.scopeCustom",
};

const ROLE_LABELS: Record<string, TranslationKey> = {
  user: "pdfExport.roleUser",
  assistant: "pdfExport.roleAssistant",
  system: "pdfExport.roleSystem",
  tool: "pdfExport.roleTool",
};

function OptionRow({
  checked,
  disabled,
  onChange,
  title,
  detail,
}: {
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
  title: string;
  detail: ReactNode;
}) {
  return (
    <label
      className={cn(
        "flex cursor-pointer items-start gap-3 px-3.5 py-2.5",
        disabled && "cursor-default opacity-50",
      )}
    >
      <Checkbox
        className="mt-0.5"
        checked={checked && !disabled}
        disabled={disabled}
        onCheckedChange={(next) => onChange(next === true)}
      />
      <span className="min-w-0">
        <span className="block text-ui-13 font-medium text-foreground">{title}</span>
        <span className="block text-ui-12 text-muted-foreground">{detail}</span>
      </span>
    </label>
  );
}

/** Options for one chat's PDF; the last choice is remembered, except which messages were picked. */
export function PdfExportDialog() {
  const t = useT();
  const title = usePdfExportDialogStore((s) => s.title);
  const open = usePdfExportDialogStore((s) => s.open);
  const requestId = usePdfExportDialogStore((s) => s.requestId);
  const saved = usePdfExportDialogStore((s) => s.prefs);
  const allRows = usePdfExportDialogStore((s) => s.rows);
  const hasThinking = usePdfExportDialogStore((s) => s.hasThinking);
  const hasModel = usePdfExportDialogStore((s) => s.hasModel);
  const resolve = usePdfExportDialogStore((s) => s.resolve);
  const scopeId = useId();
  const [prefs, setPrefs] = useState<PdfExportPrefs>(saved);
  const [picked, setPicked] = useState<number[]>([]);
  const [anchor, setAnchor] = useState<number | null>(null);
  const shiftHeld = useRef(false);
  const rows = useMemo(() => visiblePdfRows(allRows, prefs.thinking), [allRows, prefs.thinking]);
  const order = useMemo(() => rows.map((row) => row.index), [rows]);

  useEffect(() => {
    if (!open) return;
    setPrefs(saved);
    setPicked(allRows.map((row) => row.index));
    setAnchor(null);
    // Reset per request, including one that replaces a dialog still open.
  }, [open, requestId]);

  const set = <K extends keyof PdfExportPrefs>(key: K, value: PdfExportPrefs[K]) =>
    setPrefs((prev) => ({ ...prev, [key]: value }));
  // Picks of rows hidden by the thinking toggle stay, but are not exported or counted.
  const shownPicks = picked.filter((index) => order.includes(index));
  const kept = rows.filter((row) => pdfMessageKept(row.role, row.index, { ...prefs, picked: shownPicks }));

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        // Escape and the overlay must resolve, or the export's await hangs.
        if (!next) resolve(null);
      }}
    >
      <DialogContent className="gap-5 p-7 sm:max-w-[calc(520px*var(--ui-space-scale,1))]">
        <DialogHeader>
          <DialogTitle>{t("pdfExport.title")}</DialogTitle>
          <DialogDescription className="line-clamp-3 break-words">
            {t("pdfExport.description", { title })}
          </DialogDescription>
        </DialogHeader>
        <div className="divide-y divide-border/60 rounded-xl bg-muted/50 py-1">
          <OptionRow
            checked={prefs.branding}
            onChange={(on) => set("branding", on)}
            title={t("pdfExport.logo")}
            detail={t("pdfExport.logoDetail")}
          />
          <OptionRow
            checked={prefs.modelName}
            disabled={!hasModel}
            onChange={(on) => set("modelName", on)}
            title={t("pdfExport.model")}
            detail={t(hasModel ? "pdfExport.modelDetail" : "pdfExport.noModel")}
          />
          <OptionRow
            checked={prefs.thinking}
            disabled={!hasThinking}
            onChange={(on) => set("thinking", on)}
            title={t("pdfExport.thinking")}
            detail={t(hasThinking ? "pdfExport.thinkingDetail" : "pdfExport.noThinking")}
          />
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <div className="flex items-center justify-between gap-3">
            <label htmlFor={scopeId} className="text-ui-13 font-medium">
              {t("pdfExport.messages")}
            </label>
            <Select value={prefs.scope} onValueChange={(value) => set("scope", value as PdfMessageScope)}>
              <SelectTrigger id={scopeId} className="w-48">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {(Object.keys(SCOPE_LABELS) as PdfMessageScope[]).map((scope) => (
                  <SelectItem key={scope} value={scope}>
                    {t(SCOPE_LABELS[scope])}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          {prefs.scope === "custom" && (
            <>
              <div className="flex items-center justify-between text-ui-12 text-muted-foreground">
                <span>
                  {t("pdfExport.picked", { picked: shownPicks.length, total: rows.length })}
                </span>
                <span className="flex gap-3">
                  <button type="button" className="hover:text-foreground" onClick={() => setPicked(allRows.map((row) => row.index))}>
                    {t("pdfExport.all")}
                  </button>
                  <button type="button" className="hover:text-foreground" onClick={() => setPicked([])}>
                    {t("pdfExport.none")}
                  </button>
                </span>
              </div>
              <ul className="max-h-[38vh] select-none overflow-y-auto scroll-rounded rounded-xl bg-muted/50 py-1">
                {rows.map((row) => (
                  <li key={row.index}>
                    <label
                      className="flex cursor-pointer items-start gap-3 px-3.5 py-2"
                      // The checkbox toggles itself (click or Space); these only note whether shift was held.
                      onPointerDown={(event) => { shiftHeld.current = event.shiftKey; }}
                      onKeyDown={(event) => { shiftHeld.current = event.shiftKey; }}
                    >
                      <Checkbox
                        className="mt-0.5"
                        checked={picked.includes(row.index)}
                        onCheckedChange={(next) => {
                          setPicked(
                            togglePickedRange(picked, order, row.index, shiftHeld.current ? anchor : null, next === true),
                          );
                          shiftHeld.current = false;
                          setAnchor(row.index);
                        }}
                      />
                      <span className="min-w-0 flex-1">
                        <span className="block text-ui-11 font-medium text-muted-foreground">
                          {ROLE_LABELS[row.role] ? t(ROLE_LABELS[row.role]) : row.role}
                        </span>
                        <span className={cn("block truncate text-ui-13", row.thinkingOnly && "italic text-muted-foreground")}>
                          {row.preview || t("pdfExport.picture")}
                        </span>
                      </span>
                    </label>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={() => resolve(null)}>
            {t("common.cancel")}
          </Button>
          <Button
            disabled={kept.length === 0}
            onClick={() => resolve({ ...prefs, picked: prefs.scope === "custom" ? shownPicks : undefined })}
          >
            {kept.length === rows.length
              ? t("pdfExport.title")
              : t("pdfExport.exportSome", { kept: kept.length, total: rows.length })}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
