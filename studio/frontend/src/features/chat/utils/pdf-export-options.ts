// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { NamedConversationHtml } from "./conversation-html.ts";

/** Questions are the person's turns, answers the model's; instructions count as neither. */
export type PdfMessageScope = "all" | "questions" | "answers" | "custom";

export type PdfExportPrefs = {
  readonly branding: boolean;
  readonly modelName: boolean;
  readonly thinking: boolean;
  readonly scope: PdfMessageScope;
};

export type PdfExportOptions = PdfExportPrefs & {
  /** Indexes into the loaded messages; only read when scope is "custom". */
  readonly picked?: readonly number[];
};

export type PdfExportMessageRow = {
  readonly index: number;
  readonly role: string;
  readonly preview: string;
  /** A reply that is only reasoning prints only when thinking is included. */
  readonly thinkingOnly?: boolean;
};

export function visiblePdfRows(
  rows: readonly PdfExportMessageRow[],
  thinking: boolean,
): PdfExportMessageRow[] {
  return rows.filter((row) => thinking || !row.thinkingOnly);
}

/** The defaults reproduce the export as it was before these options existed. */
export const DEFAULT_PDF_EXPORT_PREFS: PdfExportPrefs = {
  branding: true,
  modelName: true,
  thinking: false,
  scope: "all",
};

const SCOPES: readonly PdfMessageScope[] = ["all", "questions", "answers", "custom"];

/** Saved prefs come from storage, so anything malformed falls back to the default. */
export function normalizePdfExportPrefs(saved: unknown): PdfExportPrefs {
  const value = (saved ?? {}) as Partial<Record<keyof PdfExportPrefs, unknown>>;
  const flag = (key: "branding" | "modelName" | "thinking") =>
    typeof value[key] === "boolean" ? (value[key] as boolean) : DEFAULT_PDF_EXPORT_PREFS[key];
  return {
    branding: flag("branding"),
    modelName: flag("modelName"),
    thinking: flag("thinking"),
    scope: SCOPES.includes(value.scope as PdfMessageScope)
      ? (value.scope as PdfMessageScope)
      : DEFAULT_PDF_EXPORT_PREFS.scope,
  };
}

export function pdfMessageKept(
  role: string,
  index: number,
  options: Pick<PdfExportOptions, "scope" | "picked">,
): boolean {
  switch (options.scope) {
    case "questions":
      return role === "user";
    case "answers":
      return role === "assistant";
    case "custom":
      return options.picked?.includes(index) ?? false;
    default:
      return true;
  }
}

export function withoutModelNames(conversation: NamedConversationHtml): NamedConversationHtml {
  return {
    title: conversation.title,
    messages: conversation.messages.map(({ model: _model, quant: _quant, ...message }) => message),
  };
}

/** Shift-click picks every row between the last click and this one, set to this row's new state. */
export function togglePickedRange(
  picked: readonly number[],
  order: readonly number[],
  index: number,
  anchor: number | null,
  checked: boolean,
): number[] {
  const from = anchor === null ? -1 : order.indexOf(anchor);
  const to = order.indexOf(index);
  const span =
    from === -1 || to === -1
      ? [index]
      : order.slice(Math.min(from, to), Math.max(from, to) + 1);
  const next = new Set(picked);
  for (const item of span) {
    if (checked) next.add(item);
    else next.delete(item);
  }
  // Not filtered by `order`: picks hidden by the thinking toggle must survive.
  return [...next].sort((a, b) => a - b);
}

export function pdfMessagePreview(text: string, max = 90): string {
  const flatten = (value: string) => value.replace(/\s+/g, " ").trim();
  // A message that is only a fence still prints, so its preview must not be empty.
  const flat = flatten(text.replace(/```[\w+-]*/g, " ")) || flatten(text);
  return flat.length > max ? `${flat.slice(0, max - 1).trimEnd()}…` : flat;
}
