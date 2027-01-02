// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isLoopbackUrl } from "./address";
import { browserPanelAvailable, panelViewsAvailable } from "./panel-availability";
import { REACT_PREVIEW_KEY_PREFIX, REACT_PREVIEW_TYPE } from "./react-preview-type";
import { useBrowserPrefsStore } from "./prefs-store";
import { shownOriginals } from "./downloads";
import { sandboxHtmlOrigins } from "@/components/assistant-ui/sandbox-html-images";
import type { SandboxHtmlTarget } from "@/components/assistant-ui/sandbox-html-open";
import { type FileViewMode, type OpenFileInput, chatTabs, useBrowserStore } from "./store";
import { type SurfaceTarget, surfaceOpenKey } from "./surfaces";

export { ClearBrowsingDataDialog } from "./clear-data-dialog";
export { BrowserToggleButton } from "./browser-toggle";
export { SurfaceTabIdContext } from "./surface-tab-context";
export { canAskWhereToSave, saveLinkAs } from "./downloads";
export { DownloadApprovalDialog } from "./download-approval";
export { type DownloadSiteDecision, useDownloadSitesStore } from "./download-sites-store";
export {
  type DownloadFolder,
  nativeDownloadFolder,
  pickNativeDownloadFolder,
  resetNativeDownloadFolder,
} from "./native-downloads";
export { BookmarksFileError, exportBookmarksFile, importBookmarksFile } from "./bookmarks-io";
export { MAX_BOOKMARKS } from "./bookmarks-store";
export { canScreenshot } from "./screenshot-support";
export { browserTabType, canShowFile, fileBarKind, textFileKind } from "./file-kind";
export { borrowedNewerFile } from "./file-read-order";
export { SEARCH_ENGINES, type SearchEngineId } from "./address";
export { HistoryFileError, importHistoryFile } from "./history-import";
export { useBrowserHistoryStore } from "./history-store";
export { useNativeBrowser } from "./native-support";
export { pinBrowserPage } from "./resize-pin";
export { FloatingResizeHandles } from "./floating-frame";
export { floatSurface } from "./floating-preview";
export { closeOrFloatBrowser } from "./close-browser";
export {
  type AnnotationScreenshots,
  type BookmarksToolbarMode,
  DEFAULT_ZOOM_STEPS,
  HISTORY_RETENTION_DAYS,
  useBrowserPrefsStore,
} from "./prefs-store";
export { type FileViewMode, type OpenFileInput, chatKeyOfThread, rereadFileWith, useBrowserStore } from "./store";
export { useBrowserAgentStore } from "./agent/agent-store";
export {
  DEFAULT_RULE as DEFAULT_AGENT_RULE,
  type HistoryAccess,
  type ScriptAccess,
  type SiteRule,
  normalizeSitePattern,
} from "./agent/permissions";

export {
  browserPanelAvailable,
  panelViewsAvailable,
  setBrowserPanelAvailable,
  setPanelViewsAvailable,
  useBrowserPanelAvailable,
} from "./panel-availability";
export { registerSurface, type SurfaceTarget } from "./surfaces";

export function useSurfaceTabId(target: SurfaceTarget | null): string | null {
  const key = target ? surfaceOpenKey(target) : null;
  return useBrowserStore((state) => (key ? (chatTabs(state).find((tab) => tab.openKey === key)?.id ?? null) : null));
}
export { PinnedPageRow, usePinnedPages } from "./pinned-page-row";
export type { PinnedPage } from "./pinned-pages-store";

export function openUrlInBrowser(url: string): boolean {
  if (!browserPanelAvailable() || !useBrowserPrefsStore.getState().openLinksInBrowser) return false;
  // A local page opens in the panel only when typed there (browser-panel.tsx): its links go to the default browser.
  if (isLoopbackUrl(url)) return false;
  useBrowserStore.getState().openUrl(url);
  return true;
}

export function openUrlInBrowserPanel(url: string): boolean {
  if (!browserPanelAvailable() || !/^https?:\/\//i.test(url)) return false;
  useBrowserStore.getState().openUrl(url);
  return true;
}

export function filesOpenInBrowser(): boolean {
  return browserPanelAvailable() && useBrowserPrefsStore.getState().openFilesInBrowser;
}

export function filesOpenInPanel(): boolean {
  if (browserPanelAvailable()) return filesOpenInBrowser();
  return panelViewsAvailable() && useBrowserStore.getState().open;
}

export function openFileInBrowser({
  sandbox,
  original,
  ...input
}: OpenFileInput & { sandbox?: SandboxHtmlTarget; original?: () => Promise<File | null> }): void {
  if (sandbox) sandboxHtmlOrigins.set(input.blob, sandbox);
  if (original) shownOriginals.set(input.blob, original);
  useBrowserStore.getState().openFile(input);
}

const htmlOpenKey = (key: string) => `file:html:${key}`;

export function openHtmlInBrowser({
  sandbox,
  key,
  name,
  code,
  view = "preview",
  diff,
  deleted,
  refetch,
}: {
  key: string;
  name: string;
  code: string | Blob;
  view?: FileViewMode;
  sandbox?: SandboxHtmlTarget;
  diff?: string | null;
  deleted?: boolean;
  /** Re-reads the file from the chat folder; the tab's Reload uses it. */
  refetch?: () => Promise<Blob>;
}): void {
  const store = useBrowserStore.getState();
  // Open sandbox files immediately. The viewer decodes them after the tab can receive refreshes.
  const blob = typeof code === "string" ? new Blob([code], { type: "text/html" }) : code;
  if (sandbox) sandboxHtmlOrigins.set(blob, sandbox);
  store.openFile({
    blob,
    name,
    contentType: "text/html",
    diff,
    deleted,
    key: `html:${key}`,
    refetch,
  });
  const tabId = useBrowserStore.getState().activeTabId;
  if (tabId) store.setFileView(tabId, { mode: view });
}

/** Opens a React component from chat as a preview tab; `key` is the artifact's id. */
export function openReactInBrowser({
  key,
  name,
  code,
  view = "preview",
}: {
  key: string;
  name: string;
  code: string;
  view?: FileViewMode;
}): void {
  const store = useBrowserStore.getState();
  store.openFile({
    blob: new Blob([code], { type: REACT_PREVIEW_TYPE }),
    name,
    contentType: REACT_PREVIEW_TYPE,
    key: `${REACT_PREVIEW_KEY_PREFIX}${key}`,
  });
  const tabId = useBrowserStore.getState().activeTabId;
  if (tabId) store.setFileView(tabId, { mode: view });
}

/** The view showing `key`'s HTML, or null if it is not on screen. */
export function useShownHtmlView(key: string): FileViewMode | null {
  return useBrowserStore((state) => {
    if (!state.open) return null;
    const tab = state.tabs.find((candidate) => candidate.id === state.activeTabId);
    if (tab?.openKey !== htmlOpenKey(key)) return null;
    return state.fileViews[tab.id]?.mode ?? "preview";
  });
}
