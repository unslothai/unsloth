// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getLocale, translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { create } from "zustand";
import { useBrowserHistoryStore } from "./history-store";

export type FinishedDownload = {
  key: string;
  name: string;
  size: number;
  contentType: string;
  url: string | null;
  nativeId?: string;
  historyId?: string;
  failed: boolean;
};

type DownloadActivity = {
  active: Record<string, string>;
  finished: FinishedDownload | null;
  finishedSequence: number;
  buttons: number;
  dismissFinished: () => void;
};

const MAX_KEPT_FILES = 8;
const keptFiles = new Map<string, { blob: Blob; name: string; contentType: string }>();

function release(finished: FinishedDownload | null): void {
  if (finished && !finished.historyId) keptFiles.delete(finished.key);
}

export const useDownloadActivity = create<DownloadActivity>((set, get) => ({
  active: {},
  finished: null,
  finishedSequence: 0,
  buttons: 0,
  dismissFinished: () => {
    release(get().finished);
    set({ finished: null });
  },
}));

export function keptDownloadFile(id: string | undefined) {
  return id ? (keptFiles.get(id) ?? null) : null;
}

const keptRows = new Set<string>();
let watchingRows = false;

/** Subscribed lazily: the history store is in the chat import cycle. */
function watchRows(): void {
  if (watchingRows) return;
  watchingRows = true;
  useBrowserHistoryStore.subscribe((state, previous) => {
    if (state.downloads === previous.downloads || keptRows.size === 0) return;
    const rows = new Set(state.downloads.map((item) => item.id));
    for (const id of keptRows) {
      if (rows.has(id)) continue;
      keptRows.delete(id);
      keptFiles.delete(id);
    }
  });
}

function keepFile(id: string, file: { blob: Blob; name: string; contentType: string }, row: boolean): void {
  keptFiles.delete(id);
  keptFiles.set(id, file);
  if (row) {
    watchRows();
    keptRows.add(id);
  }
  for (const old of [...keptFiles.keys()].slice(0, Math.max(0, keptFiles.size - MAX_KEPT_FILES))) {
    keptFiles.delete(old);
    keptRows.delete(old);
  }
}

export function mountDownloadsButton(): () => void {
  useDownloadActivity.setState((state) => ({ buttons: state.buttons + 1 }));
  return () => {
    useDownloadActivity.setState((state) => ({ buttons: state.buttons - 1 }));
    // Deferred: a tab change swaps buttons in one commit.
    queueMicrotask(() => {
      const { buttons, dismissFinished } = useDownloadActivity.getState();
      if (buttons === 0) dismissFinished();
    });
  };
}

export function beginDownload(key: string, name: string): void {
  useDownloadActivity.setState((state) => ({ active: { ...state.active, [key]: name } }));
}

export function abandonDownload(key: string): void {
  useDownloadActivity.setState((state) => {
    if (!(key in state.active)) return state;
    const active = { ...state.active };
    delete active[key];
    return { active };
  });
}

export function finishDownload(
  key: string,
  result: Omit<FinishedDownload, "key">,
  file?: { blob: Blob; name: string; contentType: string },
): boolean {
  const { finished: replaced, buttons } = useDownloadActivity.getState();
  if (replaced && !replaced.historyId) {
    const title = replaced.failed ? "browser.downloads.failed" : "browser.downloads.complete";
    toast[replaced.failed ? "error" : "success"](translate(title, {}, getLocale()), { description: replaced.name });
  }
  release(replaced);
  // An unrecorded download's native id was forgotten, so it can't open.
  const nativeId = result.historyId ? result.nativeId : undefined;
  if (file && (result.historyId || buttons > 0)) keepFile(result.historyId ?? key, file, Boolean(result.historyId));
  const active = { ...useDownloadActivity.getState().active };
  delete active[key];
  useDownloadActivity.setState((state) => ({
    active,
    finished: buttons > 0 ? { ...result, nativeId, key } : null,
    finishedSequence: state.finishedSequence + 1,
  }));
  return buttons > 0;
}
