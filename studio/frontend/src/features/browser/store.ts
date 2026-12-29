// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DocumentAnnotations } from "@/features/chat/utils/document-annotations";
import { onChatThreadsDeleted } from "@/features/chat/utils/chat-thread-tombstones";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { sameBytes } from "@/lib/same-bytes";
import { create } from "zustand";
import { localOriginOf, unwrapRedirect } from "./address";
import { followTabs, forgetMarks, markCount } from "./annotate-marks";
import type { BrowserPage } from "./api";
import { fileReadId, nextFileReadId } from "./file-read-order.ts";
import { PageCache, cacheLimits, reportedDeviceMemory } from "./page-cache";
import { copyTabPageStorage, dropTabPageStorage } from "./page-storage";
import { setShownBrowserChat } from "./panel-availability";
import { type ChatSide, defaultZoom, useBrowserPrefsStore } from "./prefs-store";
import { REACT_PREVIEW_KEY_PREFIX, REACT_PREVIEW_TYPE } from "./react-preview-type";
import { sandboxHtmlOrigins } from "@/components/assistant-ui/sandbox-html-images";
import type { SandboxHtmlTarget } from "@/components/assistant-ui/sandbox-html-open";
import { type SurfaceEntry, type SurfaceTarget, surfaceOpenKey } from "./surfaces";
import { maxZoomFor } from "./media-kind";
import { chatIsUnsaved, loadTabSession, sameKindOfChat, saveTabSession } from "./tab-session";

export type BrowserEntry =
  | { kind: "newtab"; web?: true }
  | { kind: "internal"; page: InternalPage }
  | {
      kind: "web";
      url: string;
      method?: "GET" | "POST";
      body?: string;
      /** source page for link, form, script or refresh; files reached here download on its behalf. */
      from?: string;
      temporary?: true;
    }
  | {
      kind: "file";
      fileId: string;
      name: string;
      contentType: string;
      /** show document-extracted text as text even when named .html. */
      plainText?: boolean;
      /** the tab's openKey while this entry shows, so Back restores it. */
      openKey?: string;
      chatPage?: boolean;
      /** null: known to have no changes. Left out: not known, so an open tab keeps its diff. */
      diff?: string | null;
      /** Set when openFile's diff param was explicitly null ("known to have none"). */
      diffCleared?: boolean;
      deleted?: boolean;
      pasteTitle?: string;
    }
  | SurfaceEntry;

export type InternalPage = "history" | "downloads" | "bookmarks" | "editor";

export type DeviceMode = "off" | "mobile" | "tablet";

export type ChatDock = "minimized" | "composer" | "expanded";

export type RequestEdits = (prompt: string, file?: File) => void;

export type SendAnnotations = (annotations: DocumentAnnotations, files?: File[], place?: SandboxHtmlTarget) => Promise<boolean>;

export type AttachToChat = (file: File) => Promise<boolean>;

export type FileViewMode = "preview" | "source" | "changes";

export type FileViewState = {
  mode: FileViewMode;
  /** Explicit view selections only. Dropping an invalid diff does not select a view on the user's behalf. */
  modeRevision: number;
  consoleOpen: boolean;
  errorCount: number;
  wrap: boolean;
  /** A new object scrolls to the same PDF page again. */
  pageTarget: { page: number; quote?: string } | null;
};

export const DEFAULT_FILE_VIEW: FileViewState = {
  mode: "preview",
  modeRevision: 0,
  consoleOpen: false,
  errorCount: 0,
  wrap: false,
  pageTarget: null,
};

export type BrowserTab = {
  id: string;
  history: BrowserEntry[];
  index: number;
  title: string;
  favicon: string | null;
  documentType: string | null;
  displayUrl: string | null;
  loading: boolean;
  reloadKey: number;
  openKey: string | null;
  zoom: number;
  nativeHistory: { back: boolean; forward: boolean } | null;
  nativeError: string | null;
  pageError?: boolean;
  pageHistory?: { back: boolean; forward: boolean } | null;
  typedAt?: number;
  customTitle: string | null;
  muted: boolean;
  pinnedId: string | null;
  chat: string;
  /** The chat of a used page that waits for its card, with `chat` empty until then. */
  keptFor?: string;
};

type ChatBrowser = { open: boolean; activeTabId: string | null; fullView: boolean; floating: boolean; floatedForAgent?: boolean };

export const NEW_CHAT = "new";
/** chat-page.tsx's key for a chat whose thread id it doesn't know yet. */
const UNNAMED_CHAT = "single:new";

export function chatKeyOfThread(threadId: string): string {
  return `single:${threadId}`;
}

export type OpenFileInput = {
  blob: Blob;
  name: string;
  contentType?: string;
  plainText?: boolean;
  key?: string;
  /** 1-based PDF page. */
  page?: number;
  quote?: string;
  /** null: known to have no changes. Left out: not known, so an open tab keeps its diff. */
  diff?: string | null;
  deleted?: boolean;
  pasteTitle?: string;
  /** Re-reads the file from its source; the tab's Reload uses it instead of re-showing the snapshot. */
  refetch?: () => Promise<Blob>;
};

const files = new Map<string, Blob>();

export type RereadFile = (wanted: () => boolean) => Promise<unknown>;

const MAX_REREADS = 200;
const rereads = new Map<string, RereadFile>();

export function rereadFileWith(key: string, reread: RereadFile): void {
  rereads.delete(key);
  rereads.set(key, reread);
  const [oldest] = rereads.keys();
  if (rereads.size > MAX_REREADS && oldest !== undefined) rereads.delete(oldest);
}

// Relative images still resolve from the same folder after edits or refreshes.
function copySandboxOrigin(fileId: string, blob: Blob): void {
  const previous = files.get(fileId);
  const origin = previous && sandboxHtmlOrigins.get(previous);
  if (origin) sandboxHtmlOrigins.set(blob, origin);
}

export function browserFile(fileId: string): Blob | undefined {
  return files.get(fileId);
}

const refetchers = new Map<string, () => Promise<Blob>>();

/** Reload and tool refreshes use the same reader, including for project files. */
export function fileRefetcher(openKey: string): (() => Promise<Blob>) | undefined {
  return refetchers.get(openKey);
}

// Per scope, the newest refresh token. Two refreshes for one file can have fetches in flight at
// once; the token lets a stale fetch drop itself so the newest bytes win, not whichever resolves last.
// Tokens come from one counter that never resets, so a scope entry deleted on success can never be
// handed a token an older in-flight fetch already holds.
const refreshTokens = new Map<string, number>();

/** Claim the next refresh token for `scope`; the caller checks it with isLatestRefreshToken when the fetch lands. */
export function nextRefreshToken(scope: string): number {
  const token = nextFileReadId();
  refreshTokens.set(scope, token);
  return token;
}

/** Whether `token` is still the newest for `scope`; consuming it on success keeps the map bounded. */
export function isLatestRefreshToken(scope: string, token: number): boolean {
  if (refreshTokens.get(scope) !== token) return false;
  refreshTokens.delete(scope);
  return true;
}

/**
 * The token scope for a file tab's openKey: the `file:` (and HTML `html:`) prefix stripped, so a
 * manual Reload and a tool-result refresh of the same file share one scope and order together.
 */
export function fileTokenScope(openKey: string): string {
  return openKey.replace(/^file:(html:)?/, "");
}

// One chat file shows under two keys: the plain `file:sandbox:...` view and the
// `file:html:sandbox:...` HTML preview, a tab of its own beside the source view. Nothing but a
// Reload on that one tab can reach the other, yet a Reload claims the file's shared token, so it
// owes both views its bytes. Only a chat file has a second view: a React preview or a backend file
// is one key with no counterpart, so mapping those would fan a Reload out to a key nothing shows.
const SANDBOX_OPEN_PREFIX = "file:sandbox:";
const HTML_SANDBOX_OPEN_PREFIX = "file:html:sandbox:";

/** The other view's openKey for the same chat file, or undefined when it has no second view. */
export function siblingFileOpenKey(openKey: string): string | undefined {
  if (openKey.startsWith(HTML_SANDBOX_OPEN_PREFIX))
    return openKey.replace(HTML_SANDBOX_OPEN_PREFIX, SANDBOX_OPEN_PREFIX);
  if (openKey.startsWith(SANDBOX_OPEN_PREFIX))
    return openKey.replace(SANDBOX_OPEN_PREFIX, HTML_SANDBOX_OPEN_PREFIX);
  return undefined;
}

// Record successful reads when queued, even if their bytes compare equal. A failed
// read must not suppress a good one, and a re-click only orders its own tab.
const lastFileRead = new Map<string, number>();

function canApplyFileRead(tabId: string, readId: number): boolean {
  return readId >= (lastFileRead.get(tabId) ?? 0);
}

type PageDownload = { blob: Blob; name: string; contentType: string };
const pageDownloads = new Map<string, PageDownload>();

export function setPageDownload(tabId: string, download: PageDownload | null): void {
  if (download) pageDownloads.set(tabId, download);
  else pageDownloads.delete(tabId);
}

export function pageDownload(tabId: string): PageDownload | undefined {
  return pageDownloads.get(tabId);
}

const isWeb = (url: string) => /^https?:\/\//i.test(url.trim());

let nativeWebHistory = false;

export function setNativeWebHistory(native: boolean): void {
  nativeWebHistory = native;
}

const MAX_HISTORY = 50;

const cacheLimit = cacheLimits(reportedDeviceMemory());
const pageCache = new PageCache<BrowserEntry>(cacheLimit.maxPages, cacheLimit.maxTotalBytes);

const sentFrom = new WeakMap<BrowserEntry, BrowserEntry>();

const entryIds = new WeakMap<BrowserEntry, number>();
let nextEntryId = 0;

export function entryKey(entry: BrowserEntry): number {
  let id = entryIds.get(entry);
  if (id === undefined) {
    id = nextEntryId++;
    entryIds.set(entry, id);
  }
  return id;
}

export function cachedPage(entry: BrowserEntry): BrowserPage | undefined {
  return pageCache.get(entry);
}

export function cachePage(entry: BrowserEntry, page: BrowserPage): void {
  pageCache.set(entry, page);
}

export function clearPageCache(): void {
  pageCache.clear();
}

export type ScrollPosition = { x: number; y: number };

const scrollPositions = new WeakMap<BrowserEntry, ScrollPosition & { url: string }>();

const withoutFragment = (url: string) => url.split("#")[0];

export function saveScroll(entry: BrowserEntry, position: ScrollPosition, url = entry.kind === "web" ? entry.url : ""): void {
  scrollPositions.set(entry, { x: position.x, y: position.y, url });
}

/** `loaded` is the post-redirect address, which the scroll was taken on. */
export function savedScroll(entry: BrowserEntry, loaded = entry.kind === "web" ? entry.url : ""): ScrollPosition | undefined {
  const saved = scrollPositions.get(entry);
  if (!saved || entry.kind !== "web" || withoutFragment(saved.url) !== withoutFragment(loaded)) return undefined;
  return { x: saved.x, y: saved.y };
}

// Loading a sent POST entry again asks rather than resubmitting (tab-view.tsx).
export const sentPosts = new WeakSet<BrowserEntry>();

let nextId = 0;
const newId = (prefix: string) => `${prefix}-${Date.now().toString(36)}-${(nextId++).toString(36)}`;

export function isBlankTab(tab: BrowserTab): boolean {
  return tab.history.length === 1 && tab.history[0].kind === "newtab" && !tab.customTitle && !tab.pinnedId;
}

export function isWebStart(entry: BrowserEntry | null | undefined): boolean {
  return entry?.kind === "newtab" && entry.web === true;
}

function createTab(entry: BrowserEntry, openKey: string | null = null): BrowserTab {
  return {
    id: newId("tab"),
    chat: "",
    history: [entry],
    index: 0,
    title: entry.kind === "file" ? (entry.pasteTitle ?? entry.name) : "",
    favicon: null,
    documentType: null,
    displayUrl: null,
    loading: false,
    reloadKey: 0,
    openKey,
    zoom: entry.kind === "file" ? 1 : defaultZoom(),
    nativeHistory: null,
    nativeError: null,
    customTitle: null,
    muted: false,
    pinnedId: null,
  };
}

export const MAX_TAB_TITLE_CHARS = 120;

export const reopenedFrom = new Map<string, string>();
const closedSessions = new Set<string>();

function dropClosedSessions(closed: readonly ClosedTab[]): void {
  for (const id of closedSessions) {
    if (closed.some((item) => item.tab.id === id)) continue;
    closedSessions.delete(id);
    dropTabPageStorage(id);
  }
}

// Own entry copies keep cached pages and native views separate.
function copyTab(tab: BrowserTab, temporary = false): BrowserTab {
  return {
    ...createTab({ kind: "newtab" }),
    history: tab.history.map((entry, index) => {
      const copy = { ...entry };
      // A copy going Back must not claim the original's openKey.
      if (copy.kind === "file") delete copy.openKey;
      if (temporary && copy.kind === "web") copy.temporary = true;
      // Copying a tab must not resend a form result unasked.
      if (entry.kind === "web" && entry.method === "POST") sentPosts.add(copy);
      // Native-view clicks and router moves update only displayUrl.
      if (index === tab.index && copy.kind === "web" && copy.method !== "POST" && tab.displayUrl && isWeb(tab.displayUrl)) {
        copy.url = tab.displayUrl;
      }
      return copy;
    }),
    index: tab.index,
    title: tab.title,
    favicon: tab.favicon,
    documentType: tab.documentType,
    zoom: tab.zoom,
    customTitle: tab.customTitle,
  };
}

export function currentEntry(tab: BrowserTab): BrowserEntry {
  return tab.history[tab.index] ?? { kind: "newtab" };
}

function webEntry(url: string, method?: "GET" | "POST", body?: string, from?: string, temporary?: boolean): BrowserEntry {
  const entry: Extract<BrowserEntry, { kind: "web" }> =
    method === "POST" ? { kind: "web", url, method, body } : { kind: "web", url: unwrapRedirect(url) };
  if (temporary ?? useChatRuntimeStore.getState().incognito) entry.temporary = true;
  return from ? { ...entry, from } : entry;
}

const refreshes = new Map<string, Promise<void>>();
const queuedFiles = new Set<string>();

type ClosedTab = { tab: BrowserTab; at: number };

// A restorable tab keeps its reader, but is no longer a target for live refreshes.
const closedFileReads = new WeakMap<BrowserEntry, { refetch: () => Promise<Blob>; order?: number }>();

const MAX_CLOSED_TABS = 10;
const MAX_CLOSED_FILE_BYTES = 10 * 1024 * 1024;

function reopenable(tab: BrowserTab): boolean {
  if (isBlankTab(tab)) return false;
  const bytes = tab.history.reduce((sum, entry) => sum + (entry.kind === "file" ? (files.get(entry.fileId)?.size ?? 0) : 0), 0);
  return bytes <= MAX_CLOSED_FILE_BYTES;
}

function releaseFiles(tabs: BrowserTab[]): void {
  const live = new Set<string>(queuedFiles);
  for (const tab of tabs) {
    for (const entry of tab.history) if (entry.kind === "file") live.add(entry.fileId);
  }
  for (const id of files.keys()) if (!live.has(id)) files.delete(id);
}

type BrowserState = {
  open: boolean;
  /** Holds every chat's tabs; the panel shows only `chatTabs`. */
  tabs: BrowserTab[];
  activeTabId: string | null;
  /** `open`, `activeTabId` and `fullView` belong to `chat`; other chats keep theirs in `chats`. */
  chat: string;
  chats: Record<string, ChatBrowser>;
  showChat: (chat: string) => void;
  adoptChat: (from: string, to: string) => void;
  openTabIn: (chat: string, url: string, options?: { from?: string; background?: boolean; temporary?: boolean }) => string | null;
  forgetChat: (chat: string) => void;
  revealIn: (chat: string, tabId: string) => void;
  /** Bumped on open, so the panel re-expands after a drag shut. */
  openSequence: number;
  focusAddressSequence: number;
  bookmarkSequence: number;
  device: DeviceMode;
  fullView: boolean;
  floating: boolean;
  /** Floated by a close mid-run (close-browser.ts): its own close restores the chosen layout. */
  floatedForAgent: boolean;
  chatDock: ChatDock;
  requestEdits: RequestEdits | null;
  sendAnnotations: SendAnnotations | null;
  attachToChat: AttachToChat | null;
  annotateTabId: string | null;
  annotatingTabs: readonly string[];
  setAnnotating: (tabId: string | null) => void;
  fileViews: Record<string, FileViewState>;
  setFileView: (tabId: string, patch: Partial<FileViewState>) => void;
  openPanel: () => void;
  closePanel: () => void;
  togglePanel: () => void;
  newTab: () => void;
  openBrowser: (another?: boolean) => void;
  newTabAfter: (tabId: string) => void;
  duplicateTab: (tabId: string, chat?: string, temporary?: boolean) => void;
  openPinned: (pinnedId: string, url: string, title: string) => void;
  setTabPinned: (tabId: string, pinnedId: string | null) => void;
  renamingTabId: string | null;
  setRenamingTab: (tabId: string | null) => void;
  renameTab: (tabId: string, title: string | null) => void;
  setMuted: (tabId: string, muted: boolean) => void;
  closeOtherTabs: (tabId: string) => void;
  closeTabsToRight: (tabId: string) => void;
  closeChatPages: () => void;
  openUrl: (
    url: string,
    options?: { newTab?: boolean; background?: boolean; method?: "GET" | "POST"; body?: string; from?: string },
  ) => void;
  openFile: (input: OpenFileInput) => void;
  /** Swaps new bytes into every tab showing `openKey`, in any chat; no panel focus. */
  refreshFile: (openKey: string, blob: Blob, readId?: number, reload?: boolean) => Promise<void>;
  editFile: (tabId: string, blob: Blob) => void;
  navigate: (
    tabId: string,
    request: { url: string; method?: "GET" | "POST"; body?: string; from?: string; temporary?: boolean },
    options?: { replace?: boolean },
  ) => void;
  leaveDownload: (tabId: string, entry: BrowserEntry) => void;
  goBack: (tabId: string) => void;
  goForward: (tabId: string) => void;
  /** Resolves after the file read and comparison. A failed or superseded read is not a successful Reload. */
  reload: (tabId: string) => Promise<boolean>;
  runFilePreview: (tabId: string) => Promise<void>;
  activateTab: (tabId: string) => void;
  closeTab: (tabId: string, forget?: boolean, keep?: boolean) => void;
  closed: ClosedTab[];
  reopenTab: () => BrowserTab | null;
  forgetClosedTabs: () => void;
  moveTab: (tabId: string, index: number) => void;
  updateTab: (
    tabId: string,
    patch: Partial<
      Pick<
        BrowserTab,
        | "title"
        | "favicon"
        | "documentType"
        | "displayUrl"
        | "loading"
        | "nativeHistory"
        | "nativeError"
        | "pageError"
        | "pageHistory"
        | "typedAt"
      >
    >,
  ) => void;
  focusAddress: () => void;
  bookmarkPage: () => void;
  openInternal: (page: InternalPage) => void;
  openSurface: (target: SurfaceTarget, inTabId?: string) => void;
  setZoom: (tabId: string, zoom: number) => void;
  setDevice: (device: DeviceMode) => void;
  setFullView: (fullView: boolean) => void;
  setChatDock: (dock: ChatDock) => void;
  splitWithChatOn: (side: ChatSide) => void;
  setFloating: (floating: boolean) => void;
  floatForAgent: () => void;
};

const maxZoom = (entry: BrowserEntry): number =>
  entry.kind === "file" && !entry.plainText ? maxZoomFor(entry.name, entry.contentType) : maxZoomFor("", "");

const patchTab = (tabs: BrowserTab[], tabId: string, update: (tab: BrowserTab) => BrowserTab) =>
  tabs.map((tab) => (tab.id === tabId ? update(tab) : tab));

/** A reader's zoom carries over; Back/Forward skip the new-tab default-zoom rule. */
function zoomFor(tab: BrowserTab, entry: BrowserEntry, traversal = false): number {
  const from = tab.history[tab.index];
  if (!from) return tab.zoom;
  const carried = Math.min(tab.zoom, maxZoom(entry));
  const preferred = defaultZoom();
  const at = (zoom: number) => Math.abs(tab.zoom - zoom) < 0.001;
  if (entry.kind === "web") {
    const unzoomedFile = from.kind === "file" && at(1);
    const blank = !traversal && (from.kind === "newtab" || from.kind === "internal");
    return blank || unzoomedFile ? preferred : carried;
  }
  if (entry.kind === "file" && from.kind === "web" && at(preferred)) return 1;
  return carried;
}

function routerEntry(tab: BrowserTab): BrowserEntry | null {
  const entry = currentEntry(tab);
  if (nativeWebHistory || entry.kind !== "web" || entry.method === "POST") return null;
  if (!tab.displayUrl || tab.displayUrl === entry.url) return null;
  try {
    if (new URL(tab.displayUrl).origin !== new URL(entry.url).origin) return null;
  } catch {
    return null;
  }
  return webEntry(tab.displayUrl, "GET", undefined, undefined, entry.temporary);
}

function pushEntry(tab: BrowserTab, entry: BrowserEntry, replace = false): BrowserTab {
  const zoom = zoomFor(tab, entry);
  const history = tab.history.slice(0, replace ? tab.index : tab.index + 1);
  history.push(entry);
  if (history.length > MAX_HISTORY) history.splice(0, history.length - MAX_HISTORY);
  return {
    ...tab,
    history,
    index: history.length - 1,
    title: entry.kind === "file" ? (entry.pasteTitle ?? entry.name) : "",
    favicon: null,
    documentType: null,
    displayUrl: null,
    loading: entry.kind === "web",
    openKey: null,
    nativeError: null,
    pageError: false,
    pageHistory: null,
    typedAt: undefined,
    zoom,
  };
}

function moveTo(tab: BrowserTab, index: number): BrowserTab {
  const entry = tab.history[index] ?? { kind: "newtab" };
  return {
    ...tab,
    zoom: zoomFor(tab, entry, true),
    index,
    title: entry.kind === "file" ? (entry.pasteTitle ?? entry.name) : "",
    favicon: null,
    documentType: null,
    displayUrl: null,
    loading: entry.kind === "web",
    openKey: entry.kind === "file" ? (entry.openKey ?? null) : null,
    nativeError: null,
    pageError: false,
    pageHistory: null,
    typedAt: undefined,
  };
}

export function chatTabs(state: Pick<BrowserState, "tabs" | "chat">): BrowserTab[] {
  return state.tabs.filter((tab) => tab.chat === state.chat);
}

async function releaseUnsavedChat(chat: string): Promise<void> {
  if (!(await chatIsUnsaved(chat))) return;
  const { tabs, chat: shown, updateTab } = useBrowserStore.getState();
  if (chat === shown) return;
  for (const tab of tabs) if ((tab.keptFor ?? tab.chat) === chat) updateTab(tab.id, { typedAt: undefined });
}

/** Files edited in a tab are not written back to the workspace. */
export const tabOnlyEdits = new WeakSet<Blob>();

export const useBrowserStore = create<BrowserState>((set, get) => {
  const session = loadTabSession();
  const { [NEW_CHAT]: shown, ...restoredChats } = session.chats;
  // An unsaved chat gets a new key on reload: the first chat named takes its tabs.
  let restoredShown: string | null = null;
  const claimRestored = (chat: string) => {
    if (!restoredShown || chat === NEW_CHAT || chat === UNNAMED_CHAT) return;
    const from = restoredShown;
    restoredShown = null;
    const state = get();
    if (from === chat || !sameKindOfChat(from, chat) || state.tabs.some((tab) => tab.chat === chat)) return;
    const { [from]: panel, ...chats } = state.chats;
    const tabs = state.tabs.map((tab) => (tab.chat === from ? { ...tab, chat } : tab));
    if (!panel) set({ tabs, chats });
    else if (state.chat !== chat) set({ tabs, chats: { ...chats, [chat]: panel } });
    else set({ tabs, chats, open: panel.open, activeTabId: panel.activeTabId, fullView: panel.fullView, floating: panel.floating });
  };
  if (session.shown) {
    const shownBefore = session.shown;
    void chatIsUnsaved(shownBefore).then((unsaved) => {
      if (!unsaved) return;
      restoredShown = shownBefore;
      claimRestored(get().chat);
    });
  }
  const openTab = (tab: BrowserTab, background = false, after?: string, chat = get().chat) => {
    set((state) => {
      const owned = { ...tab, chat };
      const at = after ? state.tabs.findIndex((other) => other.id === after) : -1;
      const tabs = [...state.tabs];
      tabs.splice(at < 0 ? tabs.length : at + 1, 0, owned);
      if (chat !== state.chat) {
        const saved = state.chats[chat];
        const activeTabId = background && saved?.activeTabId ? saved.activeTabId : owned.id;
        return { tabs, chats: { ...state.chats, [chat]: { open: true, fullView: saved?.fullView ?? false, floating: saved?.floating ?? false, floatedForAgent: saved?.floatedForAgent, activeTabId } } };
      }
      return {
        open: true,
        tabs,
        activeTabId: background && state.activeTabId ? state.activeTabId : owned.id,
        openSequence: state.openSequence + 1,
      };
    });
  };
  const takeBack = (match: (tab: BrowserTab) => boolean) => {
    const { tabs } = get();
    const kept = tabs.find(match);
    if (kept?.keptFor === undefined) return;
    set({ tabs: [...tabs.filter((tab) => tab !== kept), { ...kept, chat: kept.keptFor, keptFor: undefined }] });
  };
  const focusExisting = (openKey: string): boolean => {
    const existing = chatTabs(get()).find((tab) => tab.openKey === openKey);
    if (!existing) return false;
    set((state) => ({ open: true, activeTabId: existing.id, openSequence: state.openSequence + 1 }));
    return true;
  };

  // Refresh changed files in order per tab so the last reopen wins; one that failed doesn't skip the next.
  const queueFileRefresh = (
    tabId: string,
    entry: Extract<BrowserEntry, { kind: "file" }>,
    blob: Blob,
    reload = false,
  ): Promise<void> => {
    const order = lastFileRead.get(tabId);
    const previous = (refreshes.get(tabId) ?? Promise.resolve()).catch(() => undefined);
    queuedFiles.add(entry.fileId);
    const next = previous.then(async () => {
      const tab = get().tabs.find((candidate) => candidate.id === tabId);
      const shown = tab && currentEntry(tab);

      if (!tab || shown?.kind !== "file") {
        files.delete(entry.fileId);
        return;
      }

      // An in-memory edit detaches the entry's openKey; a stale reload must not clobber that edit.
      if (entry.openKey !== undefined && shown.openKey !== entry.openKey) {
        files.delete(entry.fileId);
        return;
      }

      const unchanged = await sameBytes(files.get(shown.fileId), blob);
      // A newer read, navigation or edit may have taken over during the comparison.
      const current = get().tabs.find((candidate) => candidate.id === tabId);
      if (!current || currentEntry(current) !== shown || lastFileRead.get(tabId) !== order) {
        files.delete(entry.fileId);
        return;
      }

      if (unchanged) {
        files.delete(entry.fileId);
        // Only an unchanged entry needs a nonce to run again. A changed file mounts its own viewer.
        // A reopen may also carry a newer diff or deleted flag for the same bytes (#27664):
        // no diff info leaves the shown diff alone; diffCleared says it has none.
        const nextDiff = entry.diffCleared ? undefined : entry.diff === undefined ? shown.diff : entry.diff;
        if (!reload && shown.diff === nextDiff && shown.deleted === entry.deleted) return;
        set({
          tabs: patchTab(get().tabs, tabId, (tab) => ({
            ...tab,
            reloadKey: reload ? tab.reloadKey + 1 : tab.reloadKey,
            history: tab.history.map((item) =>
              item === shown ? { ...shown, diff: nextDiff, deleted: entry.deleted } : item),
          })),
        });
        return;
      }

      const { fileViews } = get();
      const view = fileViews[tabId];
      const tabs = patchTab(get().tabs, tabId, (tab) => ({
        ...tab,
        history: tab.history.map((item) => (item === shown ? entry : item)),
      }));
      // A diff belongs to one version. Without fresh hunks, show the source without running a preview.
      set({
        tabs,
        ...(view?.mode === "changes" && !entry.diff
          ? { fileViews: { ...fileViews, [tabId]: { ...view, mode: "source" as const } } }
          : {}),
      });

      // Not releaseFiles: a later reopen's blob is stored but not referenced yet.
      const kept = [...tabs, ...get().closed.map((item) => item.tab)];
      const shownElsewhere = kept.some((other) =>
        other.history.some((item) => item.kind === "file" && item.fileId === shown.fileId),
      );
      if (!shownElsewhere) files.delete(shown.fileId);
    });
    refreshes.set(tabId, next);
    return next.finally(() => {
      queuedFiles.delete(entry.fileId);
      // Only the newest chain entry may clear the slot; an older finally would let a later refresh skip the queue.
      if (refreshes.get(tabId) === next) refreshes.delete(tabId);
    });
  };

  return {
    open: shown?.open ?? false,
    tabs: session.tabs,
    activeTabId: shown?.activeTabId ?? null,
    chat: NEW_CHAT,
    chats: restoredChats,
    showChat: (chat) => {
      forgetDeletedChats();
      claimRestored(chat);
      const state = get();
      if (chat === state.chat) return;
      const chats = { ...state.chats };
      const left = state.tabs.filter((tab) => tab.chat === state.chat);
      if (state.tabs.some((tab) => tab.typedAt !== undefined && (tab.keptFor ?? tab.chat) === state.chat)) void releaseUnsavedChat(state.chat);
      // A blank tab is remade on return, which a closed panel doesn't do, so keep it then.
      const blank = state.open && left.length === 1 && isBlankTab(left[0]) && !isWebStart(left[0].history[0]) ? left[0] : null;
      const tabs = blank ? state.tabs.filter((tab) => tab !== blank) : state.tabs;
      if (left.length > 0) {
        chats[state.chat] = {
          open: state.open,
          activeTabId: blank ? null : state.activeTabId,
          fullView: state.fullView,
          floating: state.floating,
          floatedForAgent: state.floatedForAgent,
        };
      } else {
        delete chats[state.chat];
      }
      const saved = chats[chat];
      delete chats[chat];
      const own = tabs.filter((tab) => tab.chat === chat);
      const activeTabId =
        saved && own.some((tab) => tab.id === saved.activeTabId) ? saved.activeTabId : (own.at(-1)?.id ?? null);
      const open = saved ? saved.open : state.open;
      // Not openTab: it would take composer focus, and its open bump closes the chat's research.
      const fresh = open && own.length === 0 ? { ...createTab({ kind: "newtab" }), chat } : null;
      set({
        chat,
        chats,
        tabs: fresh ? [...tabs, fresh] : tabs,
        activeTabId: fresh?.id ?? activeTabId,
        open,
        fullView: open && (saved ? saved.fullView : state.fullView),
        floating: saved?.floating ?? false,
        floatedForAgent: (saved?.floating && saved.floatedForAgent) ?? false,
        annotateTabId: null,
        renamingTabId: null,
      });
    },
    adoptChat: (from, to) => {
      if (from === to) return;
      set((state) => {
        const tabs = state.tabs.map((tab) => (tab.chat === from ? { ...tab, chat: to } : tab.keptFor === from ? { ...tab, keptFor: to } : tab));
        const chats = { ...state.chats };
        const saved = chats[from];
        delete chats[from];
        if (saved && !chats[to]) chats[to] = saved;
        const closed = state.closed.map((item) => (item.tab.chat === from ? { ...item, tab: { ...item.tab, chat: to } } : item));
        return { tabs, chats, closed, chat: state.chat === from ? to : state.chat };
      });
      for (const listener of adoptListeners) listener(from, to);
      claimRestored(to);
    },
    revealIn: (chat, tabId) => {
      takeBack((tab) => tab.id === tabId && tab.keptFor === chat);
      if (chat === get().chat) {
        if (get().activeTabId !== tabId) get().activateTab(tabId);
        if (!get().open) get().openPanel();
        return;
      }
      set((state) => ({
        chats: {
          ...state.chats,
          [chat]: {
            open: true,
            fullView: state.chats[chat]?.fullView ?? false,
            floating: state.chats[chat]?.floating ?? false,
            floatedForAgent: state.chats[chat]?.floatedForAgent,
            activeTabId: tabId,
          },
        },
      }));
    },
    openTabIn: (chat, url, options) => {
      if (!isWeb(url)) return null;
      const tab = createTab(webEntry(unwrapRedirect(url), undefined, undefined, options?.from, options?.temporary));
      openTab(tab, options?.background, undefined, chat);
      return tab.id;
    },
    forgetChat: (chat) => {
      for (const tab of get().tabs) if ((tab.keptFor ?? tab.chat) === chat) get().closeTab(tab.id, true);
      set((state) => {
        const closed = state.closed.some((item) => item.tab.chat === chat) ? state.closed.filter((item) => item.tab.chat !== chat) : state.closed;
        if (!(chat in state.chats)) return closed === state.closed ? state : { closed };
        const { [chat]: _forgotten, ...chats } = state.chats;
        return { chats, closed };
      });
      dropClosedSessions(get().closed);
      releaseFiles([...get().tabs, ...get().closed.map((item) => item.tab)]);
      forgetMarks((marked) => marked.chat === chat);
    },
    openSequence: 0,
    focusAddressSequence: 0,
    bookmarkSequence: 0,
    device: "off",
    fullView: shown?.fullView ?? false,
    floating: shown?.floating ?? false,
    floatedForAgent: false,
    chatDock: "composer",
    requestEdits: null,
    sendAnnotations: null,
    attachToChat: null,
    annotateTabId: null,
    annotatingTabs: [],
    setAnnotating: (annotateTabId) =>
      set((state) => {
        const others = state.annotatingTabs.filter((id) => id !== (annotateTabId ?? state.annotateTabId));
        return { annotateTabId, annotatingTabs: annotateTabId === null ? others : [...others, annotateTabId] };
      }),
    fileViews: {},
    setFileView: (tabId, patch) =>
      set((state) => {
        const current = state.fileViews[tabId] ?? DEFAULT_FILE_VIEW;
        const next = { ...current, ...patch };
        if (patch.mode !== undefined) next.modeRevision = current.modeRevision + 1;
        if ((Object.keys(next) as (keyof FileViewState)[]).every((key) => next[key] === current[key])) return state;
        return { fileViews: { ...state.fileViews, [tabId]: next } };
      }),
    openPanel: () => {
      if (chatTabs(get()).length === 0) {
        get().newTab();
        return;
      }
      set((state) => ({ open: true, openSequence: state.openSequence + 1 }));
    },
    closePanel: () =>
      set((state) => ({
        open: false,
        fullView: false,
        annotateTabId: null,
        ...(state.floatedForAgent ? { floating: false, floatedForAgent: false } : {}),
      })),
    togglePanel: () => (get().open ? get().closePanel() : get().openPanel()),
    newTab: () => {
      openTab(createTab({ kind: "newtab" }));
      get().focusAddress();
    },
    openBrowser: (another = false) => {
      const tabs = chatTabs(get());
      const onPage = tabs.some((tab) => tab.id === get().activeTabId && currentEntry(tab).kind === "web");
      const page = !(another && onPage) && [...tabs].reverse().find((tab) => currentEntry(tab).kind === "web" || isWebStart(currentEntry(tab)));
      if (page) {
        get().activateTab(page.id);
        get().openPanel();
        if (isWebStart(currentEntry(page))) get().focusAddress();
        return;
      }
      const start: BrowserEntry = { kind: "newtab", web: true };
      const blank = tabs.find((tab) => tab.id === get().activeTabId && isBlankTab(tab));
      if (blank) {
        set((state) => ({ tabs: patchTab(state.tabs, blank.id, (tab) => ({ ...tab, history: [start] })) }));
        get().openPanel();
      } else openTab(createTab(start));
      get().focusAddress();
    },
    newTabAfter: (tabId) => {
      openTab(createTab({ kind: "newtab" }), false, tabId);
      get().focusAddress();
    },
    duplicateTab: (tabId, chat, temporary) => {
      const tab = get().tabs.find((candidate) => candidate.id === tabId);
      if (!tab) return;
      const copy = copyTab(tab, temporary);
      copyTabPageStorage(tab.id, copy.id);
      openTab(copy, false, tabId, chat ?? tab.chat);
    },
    openPinned: (pinnedId, url, title) => {
      const shown = chatTabs(get()).find((tab) => tab.pinnedId === pinnedId);
      if (shown) {
        set((state) => ({ open: true, activeTabId: shown.id, openSequence: state.openSequence + 1 }));
        return;
      }
      if (!isWeb(url)) return;
      openTab({ ...createTab(webEntry(url)), pinnedId, title, loading: true });
    },
    setTabPinned: (tabId, pinnedId) =>
      set((state) => ({
        tabs: patchTab(state.tabs, tabId, (tab) => ({ ...tab, pinnedId })),
        closed: state.closed.map((item) => (item.tab.id === tabId ? { ...item, tab: { ...item.tab, pinnedId } } : item)),
      })),
    renamingTabId: null,
    setRenamingTab: (renamingTabId) => set({ renamingTabId }),
    renameTab: (tabId, title) => {
      const customTitle = title?.trim().slice(0, MAX_TAB_TITLE_CHARS) || null;
      set((state) => ({ tabs: patchTab(state.tabs, tabId, (tab) => ({ ...tab, customTitle })) }));
    },
    setMuted: (tabId, muted) =>
      set((state) => ({ tabs: patchTab(state.tabs, tabId, (tab) => (tab.muted === muted ? tab : { ...tab, muted })) })),
    closeOtherTabs: (tabId) => {
      for (const tab of chatTabs(get())) if (tab.id !== tabId) get().closeTab(tab.id);
    },
    closeTabsToRight: (tabId) => {
      const tabs = chatTabs(get());
      const index = tabs.findIndex((tab) => tab.id === tabId);
      if (index < 0) return;
      for (const tab of tabs.slice(index + 1)) get().closeTab(tab.id);
    },
    closeChatPages: () => {
      for (const tab of chatTabs(get())) {
        const used = tab.typedAt !== undefined && tab.openKey !== null && tab.history.length === 1;
        if (tab.history.some((entry) => entry.kind === "file" && entry.chatPage)) get().closeTab(tab.id, true, used);
      }
    },
    openUrl: (url, options) => {
      if (!isWeb(url)) return;
      if (options?.method === "POST") {
        openTab(createTab(webEntry(url, "POST", options.body ?? "", options.from)), options.background);
        return;
      }
      const target = unwrapRedirect(url);
      const openKey = `url:${target}`;
      const { activeTabId } = get();
      if (options?.newTab === false && activeTabId) {
        get().navigate(activeTabId, { url: target, from: options.from });
        set((state) => ({ open: true, openSequence: state.openSequence + 1 }));
        return;
      }
      if (options?.newTab === undefined && focusExisting(openKey)) return;
      openTab(createTab(webEntry(target, undefined, undefined, options?.from), openKey), options?.background);
    },
    openFile: ({ blob, name, contentType, plainText, key, page, quote, diff, deleted, pasteTitle, refetch }) => {
      const openKey = key ? `file:${key}` : null;
      const order = fileReadId(blob) ?? nextFileReadId();
      const fileId = newId("file");
      files.set(fileId, blob);
      const type = contentType || blob.type;
      const entry: Extract<BrowserEntry, { kind: "file" }> = {
        kind: "file",
        fileId,
        name: name || "Untitled",
        // Only a React preview opened from chat runs; a file claiming the type is text.
        contentType: type === REACT_PREVIEW_TYPE && !key?.startsWith(REACT_PREVIEW_KEY_PREFIX) ? "text/plain" : type,
        plainText,
        ...(openKey ? { openKey } : {}),
        ...(key?.startsWith("html:") ? { chatPage: true } : {}),
        ...(diff ? { diff } : {}),
        ...(diff === null ? { diffCleared: true } : {}),
        ...(deleted ? { deleted } : {}),
        ...(pasteTitle ? { pasteTitle } : {}),
      };
      if (entry.chatPage) takeBack((tab) => tab.openKey === openKey && tab.keptFor === get().chat);
      const existing = openKey ? chatTabs(get()).find((tab) => tab.openKey === openKey) : undefined;
      if (openKey && existing) {
        focusExisting(openKey);
        if (page) get().setFileView(existing.id, { pageTarget: quote ? { page, quote } : { page } });
        // A stale reopen must not store its blob: the tab keeps the newer bytes already shown.
        if (!canApplyFileRead(existing.id, order)) {
          files.delete(fileId);
          return;
        }
      }
      if (openKey && refetch) refetchers.set(openKey, refetch);
      if (existing) {
        lastFileRead.set(existing.id, order);
        void queueFileRefresh(existing.id, entry, blob);
        return;
      }
      const tab = createTab(entry, openKey);
      if (openKey) lastFileRead.set(tab.id, order);
      openTab(tab);
      if (page) get().setFileView(tab.id, { pageTarget: quote ? { page, quote } : { page } });
    },
    refreshFile: async (openKey, blob, readId = nextFileReadId(), reload = false) => {
      const pending: Promise<void>[] = [];
      for (const tab of get().tabs) {
        if (tab.openKey !== openKey) continue;
        const shown = currentEntry(tab);
        if (shown.kind !== "file" || !canApplyFileRead(tab.id, readId)) continue;
        lastFileRead.set(tab.id, readId);
        const fileId = newId("file");
        files.set(fileId, blob);
        copySandboxOrigin(shown.fileId, blob);
        pending.push(queueFileRefresh(tab.id, { ...shown, fileId, diff: undefined }, blob, reload));
      }
      await Promise.all(pending);
    },
    editFile: (tabId, blob) => {
      const tab = get().tabs.find((candidate) => candidate.id === tabId);
      const shown = tab && currentEntry(tab);
      if (shown?.kind !== "file") return;
      copySandboxOrigin(shown.fileId, blob);
      tabOnlyEdits.add(blob);
      const fileId = newId("file");
      files.set(fileId, blob);
      // No openKey: a reopen from chat would replace the edit in place.
      const { openKey: _, ...rest } = shown;
      set((state) => ({ tabs: patchTab(state.tabs, tabId, (current) => pushEntry(current, { ...rest, fileId, deleted: undefined })) }));
    },
    navigate: (tabId, request, options) => {
      if (!isWeb(request.url)) return;
      set((state) => ({
        tabs: patchTab(state.tabs, tabId, (tab) => {
          let current = currentEntry(tab);
          // A native view loses its history when rebuilt on entering or leaving a local origin.
          const rebuilt = nativeWebHistory && current.kind === "web" && localOriginOf(current.url) !== localOriginOf(request.url);
          const replace = options?.replace ?? (nativeWebHistory && current.kind === "web" && !rebuilt);
          // A rebuild must keep the address actually reached, not the one requested.
          if (rebuilt && !replace && current.kind === "web" && current.method !== "POST" && tab.displayUrl && isWeb(tab.displayUrl) && tab.displayUrl !== current.url) {
            const reached = webEntry(tab.displayUrl, "GET", undefined, undefined, current.temporary);
            tab = { ...tab, history: tab.history.map((item) => (item === current ? reached : item)) };
            current = reached;
          }
          const routed = replace ? null : routerEntry(tab);
          const moved = routed?.kind === "web" && current.kind === "web" && withoutFragment(routed.url) !== withoutFragment(current.url)
            ? webEntry(routed.url, "GET", undefined, current.from, current.temporary)
            : null;
          if (moved?.kind === "web") {
            const scroll = scrollPositions.get(current);
            if (scroll) scrollPositions.set(moved, scroll);
            const source = sentFrom.get(current);
            if (source) sentFrom.set(moved, source);
            const page = pageCache.get(current);
            pageCache.delete(current);
            if (page && page.url === moved.url) pageCache.set(moved, page);
            tab = { ...tab, history: tab.history.map((item) => (item === current ? moved : item)) };
            current = moved;
          }
          const entry = webEntry(request.url, request.method, request.body, request.from, request.temporary);
          if (request.from && !replace) sentFrom.set(entry, current);
          return pushEntry(tab, entry, replace);
        }),
      }));
    },
    leaveDownload: (tabId, entry) =>
      set((state) => ({
        tabs: patchTab(state.tabs, tabId, (tab) => {
          const previous = tab.history[tab.index - 1];
          if (currentEntry(tab) !== entry || !previous || sentFrom.get(entry) !== previous) return tab;
          const history = tab.history.filter((candidate) => candidate !== entry);
          pageCache.delete(entry);
          return moveTo({ ...tab, history }, tab.index - 1);
        }),
      })),
    goBack: (tabId) =>
      set((state) => ({
        tabs: patchTab(state.tabs, tabId, (tab) => (tab.index > 0 ? moveTo(tab, tab.index - 1) : tab)),
      })),
    goForward: (tabId) =>
      set((state) => ({
        tabs: patchTab(state.tabs, tabId, (tab) =>
          tab.index < tab.history.length - 1 ? moveTo(tab, tab.index + 1) : tab,
        ),
      })),
    runFilePreview: async (tabId) => {
      // Preview mounts the page and runs its scripts. Wait for Reload to finish
      // replacing the entry or restarting an unchanged preview before showing it.
      const { mode, modeRevision } = get().fileViews[tabId] ?? DEFAULT_FILE_VIEW;
      const loaded = await get().reload(tabId);
      const state = get();
      if (!loaded || mode === "preview" || !state.open || state.activeTabId !== tabId) return;
      const current = state.tabs.find((tab) => tab.id === tabId);
      const entry = current && currentEntry(current);
      if (entry?.kind !== "file") return;
      // Respect later choices, including reselecting Source while the read was pending.
      if (state.fileViews[tabId]?.modeRevision !== modeRevision) return;
      state.setFileView(tabId, { mode: "preview" });
    },
    reload: async (tabId) => {
      const tab = get().tabs.find((candidate) => candidate.id === tabId);
      if (!tab) return false;
      const shown = currentEntry(tab);

      // A chat file tab re-reads from disk; re-showing its snapshot would be the same stale bytes.
      const refetchKey = shown.kind === "file" ? shown.openKey : undefined;
      const refetch = refetchKey ? fileRefetcher(refetchKey) : undefined;
      if (refetchKey && refetch) {
        const sourceKey = refetchKey;
        // One scope per file, shared with tool-result refreshes, so the newest edit wins either way.
        const scope = fileTokenScope(sourceKey);
        // Two quick Reloads can have fetches in flight at once; only the newest may apply.
        const token = nextRefreshToken(scope);
        // The file's views: this Reload claims the file's token, so it owes both of them its bytes.
        const siblingKey = siblingFileOpenKey(sourceKey);
        const keys = siblingKey ? [sourceKey, siblingKey] : [sourceKey];
        try {
          const request = refetch();
          const readId = fileReadId(request) ?? token;
          const blob = await request;
          if (!isLatestRefreshToken(scope, token)) return false;
          // A navigation or edit in the pressed tab must not prevent its sibling from updating.
          await Promise.all(keys.map((key) => get().refreshFile(key, blob, readId, true)));
          const current = get().tabs.find((candidate) => candidate.id === tabId);
          if (current?.openKey !== sourceKey || lastFileRead.get(tabId) !== readId) return false;
          pageCache.delete(shown);
          return true;
        } catch (error) {
          // Gone or unreadable: the tab keeps its last good bytes.
          console.debug("[file-reload] file reload failed:", error);
          return false;
        }
      }

      pageCache.delete(shown);
      set((state) => ({
        tabs: patchTab(state.tabs, tabId, (tab) => {
          const moved = routerEntry(tab);
          if (!moved) return { ...tab, reloadKey: tab.reloadKey + 1, pageHistory: null, typedAt: undefined };
          // Swapped in place so Forward keeps its pages.
          const scroll = scrollPositions.get(currentEntry(tab));
          if (scroll) scrollPositions.set(moved, scroll);
          const next = pushEntry(tab, moved, true);
          return { ...next, history: [...next.history, ...tab.history.slice(tab.index + 1)], reloadKey: tab.reloadKey + 1 };
        }),
      }));
      return true;
    },
    activateTab: (tabId) => set({ activeTabId: tabId, annotateTabId: null }),
    moveTab: (tabId, index) =>
      set((state) => {
        // `index` is within the shown chat's tabs only.
        const strip = chatTabs(state);
        const from = strip.findIndex((tab) => tab.id === tabId);
        const to = Math.max(0, Math.min(index, strip.length - 1));
        const moved = strip[from];
        const target = strip[to];
        if (!moved || !target || from === to) return state;
        const tabs = state.tabs.filter((tab) => tab !== moved);
        const at = tabs.indexOf(target);
        tabs.splice(to > from ? at + 1 : at, 0, moved);
        return { tabs };
      }),
    closed: [],
    reopenTab: () => {
      const { closed, chat } = get();
      const last = [...closed].reverse().find((item) => item.tab.chat === chat);
      if (!last) return null;
      set({ closed: closed.filter((item) => item !== last) });
      const { tab, at } = last;
      if (tab.openKey && focusExisting(tab.openKey)) return null;
      const open = chatTabs(get());
      const pinned = tab.pinnedId ? open.find((other) => other.pinnedId === tab.pinnedId) : undefined;
      if (pinned) {
        dropClosedSessions(get().closed);
        set((state) => ({ open: true, activeTabId: pinned.id, openSequence: state.openSequence + 1 }));
        return null;
      }
      const { openKey, muted, pinnedId } = tab;
      const copy = { ...copyTab(tab), openKey, muted, pinnedId };
      copyTabPageStorage(tab.id, copy.id);
      dropClosedSessions(get().closed);
      copy.history.forEach((entry, index) => {
        const from = tab.history[index];
        if (entry.kind !== "file" || from.kind !== "file" || !from.openKey) return;
        if (open.some((other) => other.openKey === from.openKey)) return;
        entry.openKey = from.openKey;
        const read = closedFileReads.get(from);
        if (read && !refetchers.has(from.openKey)) refetchers.set(from.openKey, read.refetch);
        if (read?.order !== undefined) lastFileRead.set(copy.id, read.order);
      });
      reopenedFrom.set(copy.id, tab.id);
      openTab(copy);
      get().moveTab(copy.id, at);
      return copy;
    },
    forgetClosedTabs: () => {
      if (get().closed.length === 0) return;
      set({ closed: [] });
      dropClosedSessions([]);
      releaseFiles(get().tabs);
      const live = new Set(get().tabs.map((tab) => tab.id));
      forgetMarks((marked) => !live.has(marked.tabId));
    },
    closeTab: (tabId, forget = false, keep = false) => {
      const { tabs, activeTabId, chat } = get();
      const closing = tabs.find((tab) => tab.id === tabId);
      if (!closing) return;
      const remaining = keep ? patchTab(tabs, tabId, (tab) => ({ ...tab, chat: "", keptFor: tab.chat })) : tabs.filter((tab) => tab.id !== tabId);
      const siblings = tabs.filter((tab) => tab.chat === closing.chat);
      const index = siblings.indexOf(closing);
      const left = siblings.filter((tab) => tab !== closing);
      for (const entry of closing.history) pageCache.delete(entry);
      if (!forget && reopenable(closing)) {
        for (const entry of closing.history) {
          if (entry.kind !== "file" || !entry.openKey) continue;
          const refetch = refetchers.get(entry.openKey);
          if (refetch) closedFileReads.set(entry, { refetch, order: lastFileRead.get(tabId) });
        }
        set((state) => ({ closed: [...state.closed, { tab: closing, at: index }].slice(-MAX_CLOSED_TABS) }));
      }
      // Keep readers still reachable in another chat or through Back.
      for (const openKey of refetchers.keys()) {
        const stillReached = remaining.some(
          (tab) =>
            tab.openKey === openKey ||
            tab.history.some((entry) => entry.kind === "file" && entry.openKey === openKey),
        );
        if (!stillReached) refetchers.delete(openKey);
      }
      if (!keep) {
        lastFileRead.delete(tabId);
        closedSessions.add(tabId);
      }
      dropClosedSessions(get().closed);
      releaseFiles([...remaining, ...get().closed.map((item) => item.tab)]);
      pageDownloads.delete(tabId);
      const { [tabId]: _closed, ...fileViews } = get().fileViews;
      const annotateTabId = get().annotateTabId === tabId ? null : get().annotateTabId;
      const renamingTabId = get().renamingTabId === tabId ? null : get().renamingTabId;
      const next = (current: string | null) =>
        current === tabId ? (left[Math.min(index, left.length - 1)]?.id ?? null) : current;
      if (closing.chat !== chat) {
        const { [closing.chat]: saved, ...chats } = get().chats;
        if (saved && left.length > 0) chats[closing.chat] = { ...saved, activeTabId: next(saved.activeTabId) };
        set({ tabs: remaining, chats, annotateTabId, renamingTabId, fileViews });
        return;
      }
      if (left.length === 0) {
        set({ tabs: remaining, activeTabId: null, open: false, fullView: false, annotateTabId: null, renamingTabId, fileViews });
        return;
      }
      set({ tabs: remaining, activeTabId: next(activeTabId), annotateTabId, renamingTabId, fileViews });
    },
    updateTab: (tabId, patch) => {
      const { tabs } = get();
      const tab = tabs.find((candidate) => candidate.id === tabId);
      if (!tab) return;
      if (tab.keptFor !== undefined && "typedAt" in patch && patch.typedAt === undefined) return get().closeTab(tabId, true);
      const keys = Object.keys(patch) as (keyof typeof patch)[];
      if (keys.every((key) => tab[key] === patch[key])) return;
      set({ tabs: patchTab(tabs, tabId, (current) => ({ ...current, ...patch })) });
    },
    focusAddress: () => set((state) => ({ focusAddressSequence: state.focusAddressSequence + 1 })),
    bookmarkPage: () =>
      set((state) => {
        const tab = state.tabs.find((candidate) => candidate.id === state.activeTabId);
        return tab && currentEntry(tab).kind === "web" ? { bookmarkSequence: state.bookmarkSequence + 1 } : state;
      }),
    openInternal: (page) => {
      const openKey = `internal:${page}`;
      if (focusExisting(openKey)) return;
      openTab(createTab({ kind: "internal", page }, openKey));
    },
    openSurface: (target, inTabId) => {
      const openKey = surfaceOpenKey(target);
      const blank = inTabId ? chatTabs(get()).find((tab) => tab.id === inTabId && isBlankTab(tab)) : undefined;
      if (focusExisting(openKey)) {
        if (blank) get().closeTab(blank.id);
        return;
      }
      const entry: BrowserEntry = { kind: "surface", ...target };
      if (!blank) {
        openTab(createTab(entry, openKey));
        return;
      }
      set((state) => ({
        tabs: patchTab(state.tabs, blank.id, (tab) => ({ ...tab, history: [entry], index: 0, title: "", openKey })),
        activeTabId: blank.id,
        open: true,
        openSequence: state.openSequence + 1,
      }));
    },
    setZoom: (tabId, zoom) =>
      set((state) => ({
        tabs: patchTab(state.tabs, tabId, (tab) => ({ ...tab, zoom: Math.min(maxZoom(currentEntry(tab)), Math.max(0.25, zoom)) })),
      })),
    setDevice: (device) => set({ device }),
    setFullView: (fullView) =>
      set(
        fullView
          ? { fullView, chatDock: "composer", floating: false, floatedForAgent: false }
          : { fullView, chatDock: "composer" },
      ),
    setChatDock: (chatDock) => set({ chatDock }),
    splitWithChatOn: (chatSide) => {
      useBrowserPrefsStore.getState().setChatSide(chatSide);
      set({ fullView: false, floating: false, floatedForAgent: false });
    },
    // Marks would land on the unscaled page.
    setFloating: (floating) =>
      set(
        floating
          ? { floating, floatedForAgent: false, fullView: false, chatDock: "composer", annotateTabId: null }
          : { floating, floatedForAgent: false },
      ),
    floatForAgent: () => {
      if (get().floating) return;
      get().setFloating(true);
      set({ floatedForAgent: true });
    },
  };
});

useBrowserStore.subscribe((state) => setShownBrowserChat(state.chat));

const SESSION_FIELDS = ["tabs", "chat", "chats", "open", "activeTabId", "fullView", "floating", "floatedForAgent"] as const;
useBrowserStore.subscribe((state, previous) => {
  if (SESSION_FIELDS.some((field) => state[field] !== previous[field])) saveTabSession(state);
});

useBrowserStore.subscribe((state, previous) => {
  if (state.tabs !== previous.tabs) followTabs(state.tabs, previous.tabs);
  const shown = state.open && !state.floating ? state.activeTabId : null;
  if (shown === null || state.annotateTabId === shown || !state.annotatingTabs.includes(shown)) return;
  if (markCount(state.tabs.find((tab) => tab.id === shown)) > 0) useBrowserStore.setState({ annotateTabId: shown });
});

const adoptListeners = new Set<(from: string, to: string) => void>();

export function onChatAdopted(listener: (from: string, to: string) => void): () => void {
  adoptListeners.add(listener);
  return () => adoptListeners.delete(listener);
}

let watchingDeletes = false;

/** Hooked on first use because the chat feature imports this module. */
function forgetDeletedChats(): void {
  if (watchingDeletes) return;
  watchingDeletes = true;
  onChatThreadsDeleted((threadIds, pairIds) => {
    const store = useBrowserStore.getState();
    for (const threadId of threadIds) store.forgetChat(chatKeyOfThread(threadId));
    for (const pairId of pairIds) store.forgetChat(`compare:${pairId}`);
  });
}
