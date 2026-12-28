// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Box, Stroke } from "./edit-geometry";
import type { EditSource } from "./edit-models";

export interface UnfinishedEdit {
  key: string;
  at: number;
  name: string;
  from: Pick<EditSource, "galleryId" | "temporaryChat">;
  step: { tool: "erase"; strokes: readonly Stroke[] } | { tool: "extend"; box: Box } | { tool: "cutout"; color: number };
  left?: boolean;
}

const UNFINISHED_EDITS_KEY = "unsloth_unfinished_edits";
const KEEP_MS = 60 * 60 * 1000;

function write(edits: UnfinishedEdit[]): void {
  try {
    if (edits.length > 0) sessionStorage.setItem(UNFINISHED_EDITS_KEY, JSON.stringify(edits));
    else sessionStorage.removeItem(UNFINISHED_EDITS_KEY);
  } catch {
  }
}

function read(): UnfinishedEdit[] {
  try {
    const edits = JSON.parse(sessionStorage.getItem(UNFINISHED_EDITS_KEY) ?? "[]");
    return Array.isArray(edits) ? edits : [];
  } catch {
    return [];
  }
}

export const hasUnfinishedEdits = (): boolean => read().length > 0;

export const unfinishedKey = (): string =>
  `${Date.now().toString(36)}-${Math.random().toString(36).slice(2).padEnd(8, "0")}`;

let leaving = false;

export function rememberEdit(edit: UnfinishedEdit): void {
  write([...read(), edit]);
}

export function forgetEdit(key: string): void {
  if (!leaving) write(read().filter((edit) => edit.key !== key));
}

export function leavePage(): void {
  leaving = true;
  write(read().map((edit) => ({ ...edit, left: true })));
}

export function stayOnPage(): void {
  if (!leaving) return;
  leaving = false;
  write(read().map((edit) => ({ ...edit, left: false })));
}

export function editsToFinish(now = Date.now()): UnfinishedEdit[] {
  const edits = read().filter((edit) => edit.left && now - edit.at < KEEP_MS);
  write(edits.map((edit) => ({ ...edit, left: false })));
  return edits;
}

const STAY_MS = 5000;

if (typeof window !== "undefined") {
  // Firefox breaks requests off before pagehide.
  window.addEventListener("beforeunload", () => {
    leavePage();
    setTimeout(stayOnPage, STAY_MS);
  });
  window.addEventListener("pagehide", leavePage);
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) stayOnPage();
  });
}
