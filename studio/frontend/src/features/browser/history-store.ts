// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { type StateStorage, createJSONStorage, persist } from "zustand/middleware";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { accountDatabaseName } from "@/lib/account-transition";
import { syncAcrossWindows } from "@/lib/sync-across-windows";
import { hostOf } from "./address";
import { forgetNativeDownloads } from "./native-downloads";
import { useBrowserPrefsStore } from "./prefs-store";

export type HistoryItem = { id: string; url: string; title: string; visitedAt: number };
export type DownloadItem = {
  id: string;
  name: string;
  url: string | null;
  size: number;
  contentType: string;
  downloadedAt: number;
  nativeId?: string;
};

const MAX_HISTORY = 1000;
const MAX_DOWNLOADS = 200;
// Cap page-chosen URLs and titles so history can't fill storage.
export const MAX_URL_CHARS = 2048;
export const MAX_TITLE_CHARS = 200;

/** The extension tells whether the file runs code. */
function boundedName(name: string): string {
  if (name.length <= MAX_TITLE_CHARS) return name;
  const dot = name.lastIndexOf(".");
  const extension = dot > 0 && name.length - dot <= 32 ? name.slice(dot) : "";
  return name.slice(0, MAX_TITLE_CHARS - extension.length) + extension;
}
const MAX_ICONS = 300;
const PERSIST_DELAY_MS = 1000;
const DAY_MS = 24 * 60 * 60 * 1000;

function iconsFor(history: HistoryItem[], icons: Record<string, string>): Record<string, string> {
  const hosts = new Set(history.map((visit) => hostOf(visit.url)));
  return Object.fromEntries(Object.entries(icons).filter(([host]) => hosts.has(host)));
}

function savesHistory(temporary: boolean): boolean {
  return useBrowserPrefsStore.getState().saveHistory && !temporary && !useChatRuntimeStore.getState().incognito;
}

function retentionCutoff(): number {
  const days = useBrowserPrefsStore.getState().historyRetentionDays;
  return days > 0 ? Date.now() - days * DAY_MS : 0;
}

function deferredLocalStorage(): StateStorage & { flush: () => void } {
  const pending = new Map<string, string>();
  let timer: ReturnType<typeof setTimeout> | null = null;
  const flush = () => {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    for (const [name, value] of pending) {
      try {
        localStorage.setItem(name, value);
      } catch {
        // Quota or private mode: keep the in-memory history.
      }
    }
    pending.clear();
  };
  if (typeof window !== "undefined") {
    window.addEventListener("pagehide", flush);
    window.addEventListener("storage", (event) => {
      if (event.key !== null) pending.delete(event.key);
    });
  }
  return {
    flush,
    getItem: (name) => pending.get(name) ?? localStorage.getItem(name),
    setItem: (name, value) => {
      pending.set(name, value);
      timer ??= setTimeout(flush, PERSIST_DELAY_MS);
    },
    removeItem: (name) => {
      pending.delete(name);
      localStorage.removeItem(name);
    },
  };
}

// Removals flush at once, or another window's older deferred write could undo them.
const historyStorage = deferredLocalStorage();

let nextId = 0;
const newId = () => `${Date.now().toString(36)}-${(nextId++).toString(36)}`;

interface BrowserHistoryState {
  history: HistoryItem[];
  downloads: DownloadItem[];
  icons: Record<string, string>;
  recordVisit: (url: string, title: string, temporary?: boolean) => void;
  retitleVisit: (url: string, title: string, temporary?: boolean) => boolean;
  importVisits: (items: { url: string; title: string; visitedAt: number }[]) => { added: number; leftOut: number };
  recordIcon: (host: string, icon: string, temporary?: boolean) => void;
  recordDownload: (item: Omit<DownloadItem, "id" | "downloadedAt">, temporary?: boolean) => string | undefined;
  removeVisit: (id: string) => void;
  removeVisits: (ids: ReadonlySet<string>) => void;
  removeDownload: (id: string) => void;
  clearHistory: () => void;
  clearDownloads: () => void;
  pruneHistory: () => void;
}

export const useBrowserHistoryStore = create<BrowserHistoryState>()(
  persist(
    (set, get) => ({
      history: [],
      downloads: [],
      icons: {},
      // persist rewrites storage on every set(), so no-ops skip it.
      recordIcon: (host, icon, temporary = false) => {
        const { icons } = get();
        if (!host || icon.length > MAX_URL_CHARS || icons[host] === icon) return;
        if (!savesHistory(temporary)) return;
        const { [host]: _replaced, ...rest } = icons;
        const hosts = Object.keys(rest);
        for (const old of hosts.slice(0, Math.max(0, hosts.length + 1 - MAX_ICONS))) delete rest[old];
        set({ icons: { ...rest, [host]: icon } });
      },
      recordVisit: (url, fullTitle, temporary = false) => {
        if (url.length > MAX_URL_CHARS || !savesHistory(temporary)) return;
        set((state) => {
          const title = fullTitle.slice(0, MAX_TITLE_CHARS);
          const cutoff = retentionCutoff();
          const kept = cutoff ? state.history.filter((visit) => visit.visitedAt >= cutoff) : state.history;
          const [latest, ...rest] = kept;
          const history =
            latest?.url === url
              ? [{ ...latest, title: title || latest.title, visitedAt: Date.now() }, ...rest]
              : [{ id: newId(), url, title, visitedAt: Date.now() }, ...kept].slice(0, MAX_HISTORY);
          const icons = kept.length < state.history.length ? iconsFor(history, state.icons) : state.icons;
          return { history, icons };
        });
      },
      retitleVisit: (url, fullTitle, temporary = false) => {
        const title = fullTitle.slice(0, MAX_TITLE_CHARS);
        const { history } = get();
        const page = url.split("#")[0];
        const at = history.findIndex((visit) => visit.url.split("#")[0] === page);
        if (at >= 0 && title && history[at].title !== title && savesHistory(temporary)) {
          set({ history: history.map((visit, index) => (index === at ? { ...visit, title } : visit)) });
        }
        return at >= 0;
      },
      // Not gated on the history setting: an import is asked for.
      importVisits: (items) => {
        const state = get();
        const cutoff = retentionCutoff();
        const kept = cutoff ? state.history.filter((visit) => visit.visitedAt >= cutoff) : state.history;
        const visitKey = (visit: { url: string; visitedAt: number }) => `${visit.visitedAt} ${visit.url}`;
        const seen = new Set(kept.map(visitKey));
        const fresh: HistoryItem[] = [];
        let leftOut = 0;
        for (const item of items) {
          if (item.url.length > MAX_URL_CHARS || seen.has(visitKey(item))) continue;
          seen.add(visitKey(item));
          if (item.visitedAt < cutoff) leftOut++;
          else fresh.push({ id: newId(), url: item.url, title: item.title.slice(0, MAX_TITLE_CHARS), visitedAt: item.visitedAt });
        }
        const history = [...kept, ...fresh].sort((a, b) => b.visitedAt - a.visitedAt).slice(0, MAX_HISTORY);
        const ids = new Set(history.map((visit) => visit.id));
        const added = fresh.filter((visit) => ids.has(visit.id)).length;
        if (added > 0) {
          set({ history, icons: history.length < state.history.length + added ? iconsFor(history, state.icons) : state.icons });
        }
        return { added, leftOut: leftOut + fresh.length - added };
      },
      recordDownload: (item, temporary) => {
        // Pass temporary from download start; else the current chat decides.
        if (!useBrowserPrefsStore.getState().saveDownloadHistory || (temporary ?? useChatRuntimeStore.getState().incognito)) {
          if (item.nativeId) forgetNativeDownloads([item.nativeId]);
          return undefined;
        }
        const id = newId();
        set((state) => {
          const entry = {
            ...item,
            name: boundedName(item.name),
            url: item.url !== null && item.url.length <= MAX_URL_CHARS ? item.url : null,
            contentType: item.contentType.slice(0, MAX_TITLE_CHARS),
            id,
            downloadedAt: Date.now(),
          };
          const downloads = [entry, ...state.downloads];
          const dropped = downloads.slice(MAX_DOWNLOADS).flatMap((item) => (item.nativeId ? [item.nativeId] : []));
          forgetNativeDownloads(dropped);
          return { downloads: downloads.slice(0, MAX_DOWNLOADS) };
        });
        historyStorage.flush();
        return id;
      },
      removeVisit: (id) => get().removeVisits(new Set([id])),
      removeVisits: (ids) => {
        set((state) => {
          const history = state.history.filter((item) => !ids.has(item.id));
          return { history, icons: iconsFor(history, state.icons) };
        });
        historyStorage.flush();
      },
      removeDownload: (id) => {
        set((state) => {
          const nativeId = state.downloads.find((item) => item.id === id)?.nativeId;
          if (nativeId) forgetNativeDownloads([nativeId]);
          return { downloads: state.downloads.filter((item) => item.id !== id) };
        });
        historyStorage.flush();
      },
      clearHistory: () => {
        set({ history: [], icons: {} });
        historyStorage.flush();
      },
      clearDownloads: () => {
        set((state) => {
          // The app's registry spans accounts; forget only this one's.
          forgetNativeDownloads(state.downloads.flatMap((item) => (item.nativeId ? [item.nativeId] : [])));
          return { downloads: [] };
        });
        historyStorage.flush();
      },
      pruneHistory: () => {
        const state = get();
        const cutoff = retentionCutoff();
        if (!cutoff || state.history.every((visit) => visit.visitedAt >= cutoff)) return;
        const history = state.history.filter((visit) => visit.visitedAt >= cutoff);
        set({ history, icons: iconsFor(history, state.icons) });
      },
    }),
    {
      // Per account: a deferred write lands under the account that made it.
      name: accountDatabaseName("unsloth_browser_history"),
      version: 1,
      storage: createJSONStorage(() => historyStorage),
    },
  ),
);
syncAcrossWindows(useBrowserHistoryStore);

const PRUNE_INTERVAL_MS = 60 * 60 * 1000;

useBrowserHistoryStore.getState().pruneHistory();
if (typeof window !== "undefined" && typeof window.setInterval === "function") {
  window.setInterval(() => useBrowserHistoryStore.getState().pruneHistory(), PRUNE_INTERVAL_MS);
}
useBrowserPrefsStore.subscribe((state, previous) => {
  if (state.historyRetentionDays !== previous.historyRetentionDays) useBrowserHistoryStore.getState().pruneHistory();
});
