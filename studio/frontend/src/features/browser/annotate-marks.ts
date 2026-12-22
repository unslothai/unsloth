// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Unsent annotations, kept by tab and document rather than by the view that drew them. Also in
// sessionStorage, so they outlive a reload of this window as the tabs do (tab-session.ts).

import type { AnnotationLocation, PercentBox } from "@/features/chat/utils/document-annotations";
import { accountDatabaseName } from "@/lib/account-transition";
import { create } from "zustand";
import type { WebAnchor } from "./frame-message";
import type { BrowserTab } from "./store";

/** An element: a virtualized page's index ("" outside one), then the child steps down from there. */
export type ElementPlace = { item: string; path: number[]; tag: string };
/** Text by its character offsets in the page or document; `text` is how it starts. */
export type TextPlace = { item: string; start: number; end: number; text: string };
export type Place = ElementPlace | TextPlace;

/** A drag's box, offset from its content so it scrolls with it, at the zoom and page width it was drawn at. */
export type DragFrame = { left: number; top: number; width: number; height: number; zoom: number; item?: number };

/** `view`: the file view (preview, source, changes) a mark was made in; its place means nothing in another. */
export type MarkAnchor =
  | { kind: "text"; view: string; places: Place[]; frame?: DragFrame }
  | { kind: "lines"; view: string; first: number; last: number; text: string }
  /** Displayed row numbers and column letters; null runs to the sheet's edge. */
  | { kind: "cells"; view: string; sheet: string; rows: [number, number] | null; columns: [string, string] | null }
  | { kind: "area"; view: string; on: ElementPlace; box: PercentBox }
  /** On a web page, which finds its own marks (`_ANNOTATE_JS` in routes/browser.py). */
  | { kind: "web"; id: number; saved: WebAnchor | null };

export type SavedMark = {
  id: number;
  quote: string;
  request: string;
  location?: AnnotationLocation;
  anchor: MarkAnchor;
};

type MarkedDocument = {
  tabId: string;
  chat: string;
  document: string;
  marks: SavedMark[];
  /** A temporary chat's: never stored. */
  temporary?: boolean;
};

const MAX_DOCUMENTS = 30;
const MAX_STORED_CHARS = 1_000_000;
const STORAGE_KEY = accountDatabaseName("unsloth_browser_marks");
const NO_MARKS: SavedMark[] = [];

type MarkedTab = Pick<BrowserTab, "id" | "chat" | "history" | "index" | "displayUrl" | "openKey" | "loading">;

/** What the tab shows, by a name that outlives a reload; null for a tab of Unsloth's own tools. */
export function documentOf(tab: MarkedTab): string | null {
  const entry = tab.history[tab.index];
  if (!entry || entry.kind === "newtab") return "newtab";
  if (entry.kind === "surface") return null;
  if (entry.kind === "internal") return `internal:${entry.page}`;
  if (entry.kind === "file") return `file:${entry.openKey ?? tab.openKey ?? entry.fileId}`;
  const url = tab.displayUrl ?? entry.url;
  // A plain fragment is a place on the page; a routed one is another page.
  const hash = url.indexOf("#");
  return `web:${hash === -1 || /^#[/!]/.test(url.slice(hash)) ? url : url.slice(0, hash)}`;
}

/** The key `tab`'s marks are under. */
export function marksKey(tab: MarkedTab): string | null {
  const document = documentOf(tab);
  return document === null ? null : `${tab.id} ${document}`;
}

function sessionStore(): Storage | null {
  try {
    return globalThis.sessionStorage ?? null;
  } catch {
    return null;
  }
}

const ANCHORS = new Set<unknown>(["text", "lines", "cells", "area", "web"]);

function isMark(value: unknown): value is SavedMark {
  if (!value || typeof value !== "object") return false;
  const { id, quote, request, anchor } = value as Record<string, unknown>;
  return (
    Number.isSafeInteger(id) &&
    typeof quote === "string" &&
    typeof request === "string" &&
    ANCHORS.has((anchor as { kind?: unknown } | null | undefined)?.kind)
  );
}

export function parseMarks(raw: string | null): Record<string, MarkedDocument> {
  if (!raw) return {};
  try {
    const saved = JSON.parse(raw) as { version?: unknown; documents?: unknown } | null;
    if (saved?.version !== 1 || !saved.documents || typeof saved.documents !== "object") return {};
    const documents: Record<string, MarkedDocument> = {};
    for (const [key, value] of Object.entries(saved.documents as Record<string, Partial<MarkedDocument> | null>)) {
      const { tabId, chat, document, marks } = value ?? {};
      if (typeof tabId !== "string" || typeof chat !== "string" || typeof document !== "string" || !Array.isArray(marks)) continue;
      const kept = marks.filter(isMark);
      if (kept.length > 0) documents[key] = { tabId, chat, document, marks: kept };
    }
    return documents;
  } catch {
    return {};
  }
}

/** Null when there is nothing to keep; the oldest documents go first when it is too much. */
export function serializeMarks(documents: Record<string, MarkedDocument>): string | null {
  const kept = Object.entries(documents).filter(([, { temporary, marks }]) => !temporary && marks.length > 0);
  for (let start = 0; start < kept.length; start++) {
    const text = JSON.stringify({ version: 1, documents: Object.fromEntries(kept.slice(start)) });
    if (text.length <= MAX_STORED_CHARS) return text;
  }
  return null;
}

type MarksState = { documents: Record<string, MarkedDocument> };

export const useAnnotateMarks = create<MarksState>(() => ({
  documents: parseMarks(readStored()),
}));

function readStored(): string | null {
  try {
    return sessionStore()?.getItem(STORAGE_KEY) ?? null;
  } catch {
    return null;
  }
}

let written: string | null = null;
useAnnotateMarks.subscribe(({ documents }) => {
  const next = serializeMarks(documents);
  if (next === written) return;
  written = next;
  try {
    if (next === null) sessionStore()?.removeItem(STORAGE_KEY);
    else sessionStore()?.setItem(STORAGE_KEY, next);
  } catch {
    // Quota or private mode.
  }
});

export function marksOf(key: string | null, documents = useAnnotateMarks.getState().documents): SavedMark[] {
  return (key !== null && documents[key]?.marks) || NO_MARKS;
}

export const markCount = (tab: MarkedTab | undefined, documents?: MarksState["documents"]): number =>
  tab ? marksOf(marksKey(tab), documents).length : 0;

function setMarks(key: string, update: (marks: SavedMark[]) => SavedMark[]): void {
  useAnnotateMarks.setState(({ documents }) => {
    const { [key]: document, ...others } = documents;
    if (!document) return { documents };
    const marks = update(document.marks);
    // Last, so the newest is the last to go.
    return { documents: marks.length > 0 ? { ...others, [key]: { ...document, marks } } : others };
  });
}

/** Adds a mark to what `tab` shows; its id, or null when that can't be marked. */
export function addMark(tab: MarkedTab, mark: Omit<SavedMark, "id">, temporary = false): number | null {
  const document = documentOf(tab);
  const key = marksKey(tab);
  if (document === null || key === null) return null;
  const id = nextMarkId();
  useAnnotateMarks.setState(({ documents }) => {
    const { [key]: known, ...others } = documents;
    const marks = [...(known?.marks ?? []), { ...mark, id }];
    const entries = Object.entries(others).slice(-(MAX_DOCUMENTS - 1));
    return {
      documents: {
        ...Object.fromEntries(entries),
        [key]: { tabId: tab.id, chat: tab.chat, document, marks, ...(temporary && { temporary }) },
      },
    };
  });
  return id;
}

let issued = 0;

function nextMarkId(): number {
  let last = 0;
  for (const { marks } of Object.values(useAnnotateMarks.getState().documents)) {
    for (const { id } of marks) last = Math.max(last, id);
  }
  issued = Math.max(issued, last) + 1;
  return issued;
}

export function commentOn(key: string, id: number, request: string): void {
  setMarks(key, (marks) => marks.map((mark) => (mark.id === id ? { ...mark, request } : mark)));
}

/** Takes marks out; the call it returns puts them back where they were, between any made since. */
export function removeMarks(key: string, ids: readonly number[]): () => void {
  const document = useAnnotateMarks.getState().documents[key];
  if (!document) return () => {};
  const before = document.marks;
  const removed = new Set(ids);
  setMarks(key, (marks) => marks.filter((mark) => !removed.has(mark.id)));
  return () =>
    useAnnotateMarks.setState(({ documents }) => {
      const now = documents[key]?.marks ?? NO_MARKS;
      const held = new Map(now.map((mark) => [mark.id, mark]));
      const known = new Set(before.map((mark) => mark.id));
      const marks = [
        ...before.flatMap((mark) => held.get(mark.id) ?? (removed.has(mark.id) ? [mark] : [])),
        ...now.filter((mark) => !known.has(mark.id)),
      ];
      return { documents: { ...documents, [key]: { ...(documents[key] ?? document), marks } } };
    });
}

/** The page moved itself to another address of the same path (a filter, a tab), so it is still the page that was marked. */
function sameLoadedPage(before: MarkedTab, now: MarkedTab): boolean {
  if (before.loading || now.loading || before.displayUrl === now.displayUrl) return false;
  if (before.history[before.index] !== now.history[now.index]) return false;
  const [from, to] = [documentOf(before), documentOf(now)].map((document) => document?.split(/[?#]/, 1)[0]);
  return from === to;
}

/** Keeps marks with their document as tabs change: a page that rewrites its address, a chat that gets
 *  its id, and a document opened again after its tab closed or the window reloaded. */
export function followTabs(tabs: readonly MarkedTab[], previous: readonly MarkedTab[] = []): void {
  const { documents } = useAnnotateMarks.getState();
  if (Object.keys(documents).length === 0) return;
  const next: Record<string, MarkedDocument> = {};
  let changed = false;
  for (const [key, marked] of Object.entries(documents)) {
    const owner = tabs.find((tab) => tab.id === marked.tabId);
    const before = owner && previous.find((tab) => tab.id === owner.id);
    const moved = owner && before && marksKey(before) === key && sameLoadedPage(before, owner);
    const heir = owner ?? tabs.find((tab) => tab.chat === marked.chat && documentOf(tab) === marked.document);
    const to = heir && (moved || !owner) ? marksKey(heir) : key;
    const nextKey = to !== null && (to === key || !documents[to]) ? to : key;
    const document = nextKey === key ? marked.document : (documentOf(heir!) ?? marked.document);
    const tabId = nextKey === key ? marked.tabId : heir!.id;
    const chat = owner?.chat ?? marked.chat;
    changed ||= nextKey !== key || chat !== marked.chat;
    next[nextKey] = nextKey === key && chat === marked.chat ? marked : { ...marked, tabId, chat, document };
  }
  if (changed) useAnnotateMarks.setState({ documents: next });
}

/** Drops the marks `gone` holds for: a deleted chat's, or closed tabs' when browsing data is cleared. */
export function forgetMarks(gone: (document: { tabId: string; chat: string }) => boolean): void {
  const { documents } = useAnnotateMarks.getState();
  const kept = Object.entries(documents).filter(([, marked]) => !gone(marked));
  if (kept.length !== Object.keys(documents).length) useAnnotateMarks.setState({ documents: Object.fromEntries(kept) });
}
