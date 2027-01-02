// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useChatRuntimeStore } from "@/features/chat";
import { requestFind } from "@/features/find-in-page";
import { zoomScopeFromChord } from "@/features/interface-zoom";
import { useLocale, useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { openExternalLink } from "@/lib/open-link";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { memo, useCallback, useEffect, useState } from "react";
import { fileNameFromUrl, hostOf } from "./address";
import { documentOf } from "./annotate-marks";
import { agentDownloadRule, stricterDownloadRule } from "./agent/agent-store";
import { BrowserFetchError, type BrowserPage, fetchBrowserPage } from "./api";
import { reopenClosedTab } from "./native-support";
import { proxiedFavicon } from "./favicon";
import { saveBrowserDownload, saveBrowserDownloadOnClick, saveLinkedFile } from "./downloads";
import { formatSize } from "./download-format";
import { savesFile } from "./file-kind";
import { FileView } from "./file-view";
import { BROWSER_FIND_TARGET, pageLoadedForFind, receiveFindResult } from "./find";
import { useBrowserHistoryStore } from "./history-store";
import { InternalPageView } from "./internal-pages";
import { useNativeBrowser } from "./native-view";
import { NewTabPage } from "./new-tab-page";
import { SurfaceTabView } from "./surface-tab";
import { SurfaceTabIdContext } from "./surface-tab-context";
import { useBrowserPrefsStore } from "./prefs-store";
import { fitZoomToPage, zoomTab } from "./zoom";
import { frameNotice } from "./frame-message";
import type { FrameMessage } from "./page-frame";
import { PageFrame } from "./page-frame";
import {
  type BrowserEntry,
  type BrowserTab,
  browserFile,
  cachePage,
  cachedPage,
  currentEntry,
  isWebStart,
  entryKey,
  saveScroll,
  savedScroll,
  sentPosts,
  setPageDownload,
  useBrowserStore,
} from "./store";
import { LineBox } from "@/components/ui/line-box";

type LoadState =
  | { status: "loading" }
  | { status: "error"; message: string; botCheck: boolean; resubmit?: boolean; sizeLimit?: number | null; harmful?: boolean }
  | { status: "ready"; page: BrowserPage };

const resubmits = new WeakSet<BrowserEntry>();

function sameOrigin(url: string, origin: string): boolean {
  try {
    return new URL(url).origin === origin;
  } catch {
    return false;
  }
}

function safeFavicon(url: string | null): string | null {
  if (!url) return null;
  if (/^data:image\//i.test(url)) return url;
  try {
    const parsed = new URL(url);
    if (!/^https?:$/.test(parsed.protocol) || parsed.origin === window.location.origin) return null;
    return parsed.href;
  } catch {
    return null;
  }
}

function pageAddress(tab: BrowserTab | undefined): string | undefined {
  const entry = tab ? currentEntry(tab) : null;
  return tab && entry?.kind === "web" ? (tab.displayUrl ?? entry.url) : undefined;
}

// Per tab, whether the current load began beside a temporary chat.
const temporaryLoads = new Map<string, boolean>();

function loadTemporary(tabId: string, entry: BrowserEntry): boolean {
  return (entry.kind === "web" && entry.temporary === true) || temporaryLoads.get(tabId) === true;
}

function useFrameMessages(tabId: string, origin: string | null, entry: BrowserEntry) {
  const t = useT();
  return useCallback(
    (message: FrameMessage) => {
      const store = useBrowserStore.getState();
      switch (message.type) {
        case "navigate": {
          const from = pageAddress(store.tabs.find((candidate) => candidate.id === tabId));
          if (message.newTab) {
            store.openUrl(message.url, {
              newTab: true,
              background: message.background && !useBrowserPrefsStore.getState().switchToNewTabs,
              method: message.method,
              body: message.body,
              from,
            });
          } else {
            store.navigate(tabId, { url: message.url, method: message.method, body: message.body, from }, { replace: message.replace });
          }
          break;
        }
        case "external":
          openExternalLink(message.url);
          break;
        case "download": {
          const tab = store.tabs.find((candidate) => candidate.id === tabId);
          const entry = tab ? currentEntry(tab) : null;
          const site = pageAddress(tab);
          if (!site || !entry) break;
          const temporary = loadTemporary(tabId, entry) || undefined;
          if ("url" in message) {
            // Pages can post any address: only one on the page's own site saves.
            if (!origin || !sameOrigin(message.url, origin)) break;
            const atClick = agentDownloadRule(tabId, site, message.url);
            const agentRule = (fileUrl: string) => stricterDownloadRule(atClick, agentDownloadRule(tabId, site, fileUrl));
            saveLinkedFile(message.url, message.name, { site, temporary, agentRule }, message.askFirst);
            break;
          }
          const download = {
            blob: message.blob,
            name: message.name,
            contentType: message.blob.type,
            url: site,
            site,
            temporary,
            agentRule: agentDownloadRule(tabId, site, site),
          };
          if (message.askFirst) saveBrowserDownloadOnClick(download);
          else void saveBrowserDownload(download);
          break;
        }
        case "loaded": {
          store.updateTab(tabId, { title: message.title, favicon: null, loading: false });
          pageLoadedForFind(tabId);
          const tab = store.tabs.find((candidate) => candidate.id === tabId);
          const entry = tab ? currentEntry(tab) : null;
          const favicon = safeFavicon(message.favicon);
          // Icons are kept by site, so they still show once the tab is gone.
          if (favicon && tab && entry?.kind === "web") {
            useBrowserHistoryStore.getState().recordIcon(hostOf(tab.displayUrl ?? entry.url), favicon, loadTemporary(tabId, entry));
          }
          if (favicon && entry) {
            void proxiedFavicon(favicon).then((icon) => {
              const now = useBrowserStore.getState().tabs.find((candidate) => candidate.id === tabId);
              if (icon && now && currentEntry(now) === entry) useBrowserStore.getState().updateTab(tabId, { favicon: icon });
            });
          }
          // POST results can't be revisited, so they stay out of history.
          if (tab && entry?.kind === "web" && entry.method !== "POST") {
            useBrowserHistoryStore.getState().recordVisit(tab.displayUrl ?? entry.url, message.title, loadTemporary(tabId, entry));
          }
          break;
        }
        case "findResult":
          receiveFindResult(tabId, message.count, message.active);
          break;
        case "title":
          if (message.title) {
            store.updateTab(tabId, { title: message.title });
            const address = pageAddress(store.tabs.find((candidate) => candidate.id === tabId));
            if (address) useBrowserHistoryStore.getState().retitleVisit(address, message.title, loadTemporary(tabId, entry));
          }
          break;
        case "url":
          // Same origin only, or a page could spoof the address bar.
          if (origin && sameOrigin(message.url, origin)) {
            const tab = store.tabs.find((candidate) => candidate.id === tabId);
            const moved = message.url.split("#")[0] !== pageAddress(tab)?.split("#")[0];
            store.updateTab(tabId, { displayUrl: message.url });
            if (message.pushed && moved) {
              useBrowserHistoryStore.getState().recordVisit(message.url, tab?.title ?? "", loadTemporary(tabId, entry));
            }
          }
          break;
        case "reload":
          store.reload(tabId);
          break;
        case "back":
          store.goBack(tabId);
          break;
        case "forward":
          store.goForward(tabId);
          break;
        case "scroll": {
          const tab = store.tabs.find((candidate) => candidate.id === tabId);
          saveScroll(entry, { x: message.x, y: message.y }, pageAddress(tab) ?? (entry.kind === "web" ? entry.url : ""));
          break;
        }
        case "history":
          store.updateTab(tabId, { pageHistory: { back: message.back, forward: message.forward } });
          break;
        case "typed":
          store.updateTab(tabId, { typedAt: message.reset ? undefined : Date.now() });
          break;
        case "upload":
        case "scriptNavigation":
        case "needsBrowser": {
          // Read at click time: the notice can outlive a pushState to another route.
          const pageUrl = () => {
            const tab = useBrowserStore.getState().tabs.find((candidate) => candidate.id === tabId);
            const entry = tab ? currentEntry(tab) : null;
            return tab?.displayUrl ?? (entry?.kind === "web" ? entry.url : null);
          };
          const shown = pageUrl();
          toast(t(`browser.error.${message.type}`), {
            ...frameNotice(message.type, tabId),
            action: shown
              ? { label: t("browser.openExternal"), onClick: () => openExternalLink(pageUrl() ?? shown) }
              : undefined,
          });
          break;
        }
        case "shortcut": {
          const { key } = message;
          const run = () => {
            if (key === "l") store.focusAddress();
            else if (key === "f") requestFind(BROWSER_FIND_TARGET);
            else if (key === "t") message.shift ? reopenClosedTab() : store.newTab();
            else if (key === "w") store.closeTab(tabId);
            else if (key === "r") store.reload(tabId);
            else if (key === "d") store.bookmarkPage();
          };
          // A full screen page covers the panel; leave it first so the result shows.
          if (document.fullscreenElement) void document.exitFullscreen().catch(() => undefined).then(run);
          else run();
          break;
        }
        case "zoom":
          // A key goes through the scope, so the View menu repeating it doesn't zoom twice.
          if (message.wheel) zoomTab(tabId, message.direction);
          else zoomScopeFromChord({ contains: () => true, zoom: (direction) => zoomTab(tabId, direction) }, message.direction);
          break;
      }
    },
    [tabId, origin, entry, t],
  );
}

// Stands in for the app name while translating, so it can be a link.
const APP_MARK = "\u0000";
const DESKTOP_APP_URL = "https://github.com/unslothai/unsloth#-get-started";

function PageError({
  url,
  message,
  botCheck = false,
  resubmit = false,
  sizeLimit = null,
  harmful = false,
  onRetry,
}: {
  url: string;
  message: string;
  botCheck?: boolean;
  resubmit?: boolean;
  sizeLimit?: number | null;
  harmful?: boolean;
  onRetry: () => void;
}) {
  const t = useT();
  const locale = useLocale();
  const tooLarge = sizeLimit !== null;
  const elsewhere = botCheck || tooLarge;
  return (
    <div className="m-auto flex max-w-md flex-col items-center gap-3 px-6 text-center">
      <p className="text-base font-medium text-foreground">
        {t(botCheck ? "browser.error.botCheckTitle" : tooLarge ? "browser.error.tooLargeTitle" : "browser.error.title")}
      </p>
      <p className="text-sm text-muted-foreground">
        {resubmit
          ? t("browser.error.resubmit")
          : harmful
            ? t("browser.blockHarmfulSettingDescription")
          : tooLarge
            ? t("browser.error.tooLargeDescription", { host: hostOf(url), limit: formatSize(sizeLimit, locale) })
          : botCheck && !isTauri
            ? // The desktop app's native views pass these checks; point web users there.
              t("browser.error.botCheckDescriptionWeb", { host: hostOf(url), app: APP_MARK })
                .split(APP_MARK)
                .flatMap((part, index) =>
                  index === 0
                    ? [part]
                    : [
                        <a
                          key={index}
                          href={DESKTOP_APP_URL}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="font-semibold text-foreground underline decoration-border underline-offset-2 transition-colors hover:decoration-foreground"
                        >
                          {t("browser.error.desktopApp")}
                        </a>,
                        part,
                      ],
                )
            : t(botCheck ? "browser.error.botCheckDescription" : "browser.error.description", {
                host: hostOf(url),
              })}
      </p>
      {message && !tooLarge && !harmful ? (
        <LineBox as="p" className="break-all bg-muted/60 px-3 py-2 font-mono text-xs text-muted-foreground">{message}</LineBox>
      ) : null}
      <div className="mt-1 flex gap-2">
        <Button type="button" variant={elsewhere ? "ghost" : "outline"} size="sm" onClick={onRetry}>
          {t("browser.error.retry")}
        </Button>
        {harmful ? null : (
          <Button type="button" variant={elsewhere ? "dark" : "ghost"} size="sm" onClick={() => openExternalLink(url)}>
            {t("browser.openExternal")}
          </Button>
        )}
      </div>
    </div>
  );
}

function WebPage({
  tab,
  entry,
}: {
  tab: BrowserTab;
  entry: Extract<BrowserEntry, { kind: "web" }>;
}) {
  const { url, method, body } = entry;
  const { reloadKey } = tab;
  const [state, setState] = useState<LoadState>(() => {
    const page = cachedPage(entry);
    if (page) return { status: "ready", page };
    if (method === "POST" && sentPosts.has(entry) && !resubmits.has(entry)) {
      return { status: "error", message: "", botCheck: false, resubmit: true };
    }
    return { status: "loading" };
  });
  const blocked = state.status === "error" && state.resubmit === true;
  const pageOrigin = state.status === "ready" ? new URL(state.page.url).origin : null;
  const onFrameMessage = useFrameMessages(tab.id, pageOrigin, entry);
  // A notice's action opens the tab's current address, so dismiss it with its page.
  useEffect(
    () => () => {
      for (const type of ["upload", "scriptNavigation", "needsBrowser"] as const) {
        toast.dismiss(frameNotice(type, tab.id).id);
      }
    },
    [tab.id],
  );
  const updateTab = useBrowserStore((store) => store.updateTab);
  const reload = useBrowserStore((store) => store.reload);

  useEffect(() => {
    temporaryLoads.set(tab.id, entry.temporary === true || useChatRuntimeStore.getState().incognito);
    const show = (page: BrowserPage) => {
      if (page.kind === "raw") {
        const name = page.fileName ?? fileNameFromUrl(page.url);
        setPageDownload(tab.id, { blob: page.blob, name, contentType: page.contentType });
        fitZoomToPage(tab.id, true);
        updateTab(tab.id, {
          loading: false,
          title: name,
          displayUrl: page.url,
          documentType: page.contentType,
          pageError: false,
        });
        if (method !== "POST") useBrowserHistoryStore.getState().recordVisit(page.url, name, loadTemporary(tab.id, entry));
      } else {
        fitZoomToPage(tab.id, false);
        updateTab(tab.id, {
          title: hostOf(page.url),
          displayUrl: page.url === url ? null : page.url,
          pageError: false,
        });
      }
    };
    const cached = cachedPage(entry);
    if (cached) {
      show(cached);
      return () => setPageDownload(tab.id, null);
    }
    if (blocked) {
      updateTab(tab.id, { loading: false, title: hostOf(url), pageError: true });
      return;
    }
    if (method === "POST") {
      sentPosts.add(entry);
      resubmits.delete(entry);
    }
    const controller = new AbortController();
    updateTab(tab.id, { loading: true });
    // Read now: a slow download can outlast the agent's run.
    const agentRuleAtStart = agentDownloadRule(tab.id, entry.from ?? url, url);
    const { blockAds, blockHarmful } = useBrowserPrefsStore.getState();
    fetchBrowserPage({ url, method, body, errorPage: true, initiator: entry.from, blocking: { blockAds, blockHarmful } }, controller.signal)
      .then((page) => {
        cachePage(entry, page);
        setState({ status: "ready", page });
        show(page);
        // Unsupported files download only on fresh loads, so revisits don't prompt again.
        if (page.kind === "raw") {
          const name = page.fileName ?? fileNameFromUrl(page.url);
          if (savesFile(name, page.contentType, page.attachment)) {
            // Site is the sender or requested URL, so a redirect target's permission can't apply.
            void saveBrowserDownload({ blob: page.blob, name, contentType: page.contentType, url: page.url, site: entry.from ?? url, temporary: loadTemporary(tab.id, entry) || undefined, agentRule: stricterDownloadRule(agentRuleAtStart, agentDownloadRule(tab.id, entry.from ?? url, page.url)) });
            if (entry.kind === "web" && entry.from) useBrowserStore.getState().leaveDownload(tab.id, entry);
          }
        }
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setState({
          status: "error",
          message: error instanceof Error ? error.message : String(error),
          botCheck: error instanceof BrowserFetchError && error.botCheck,
          sizeLimit: error instanceof BrowserFetchError ? error.sizeLimit : null,
          harmful: error instanceof BrowserFetchError && error.harmful,
        });
        updateTab(tab.id, { loading: false, title: hostOf(url), pageError: true });
      });
    return () => {
      controller.abort();
      setPageDownload(tab.id, null);
    };
  }, [entry, url, method, body, reloadKey, blocked, tab.id, updateTab]);

  useEffect(
    () => () => {
      const now = useBrowserStore.getState().tabs.find((candidate) => candidate.id === tab.id);
      if (now && currentEntry(now) === entry && now.reloadKey === reloadKey) updateTab(tab.id, { loading: false, typedAt: undefined });
    },
    [tab.id, entry, reloadKey, updateTab],
  );

  if (state.status === "loading") return <div className="size-full bg-background" />;
  if (state.status === "error") {
    return (
      <PageError
        url={url}
        message={state.message}
        botCheck={state.botCheck}
        resubmit={state.resubmit}
        sizeLimit={state.sizeLimit}
        harmful={state.harmful}
        onRetry={() => {
          if (state.resubmit) resubmits.add(entry);
          reload(tab.id);
        }}
      />
    );
  }
  const { page } = state;
  if (page.kind === "raw") {
    return (
      <FileView
        blob={page.blob}
        name={page.fileName ?? fileNameFromUrl(page.url)}
        contentType={page.contentType}
        scale={tab.zoom}
        saved={page.attachment}
        place={placeOf(tab, loadTemporary(tab.id, entry))}
      />
    );
  }
  return (
    <PageFrame
      html={page.html}
      url={page.url}
      base={page.base}
      ownBase={page.ownBase === true}
      anyOrigin={page.anyOrigin === true}
      siteCookies={page.siteCookies === true}
      block={page.block}
      refresh={page.refresh}
      title={tab.title || hostOf(page.url)}
      tabId={tab.id}
      zoom={tab.zoom}
      muted={tab.muted}
      scroll={savedScroll(entry, page.url)}
      onMessage={onFrameMessage}
    />
  );
}

function NativePage({ tab, entry }: { tab: BrowserTab; entry: Extract<BrowserEntry, { kind: "web" }> }) {
  const reload = useBrowserStore((store) => store.reload);
  if (tab.nativeError) {
    return (
      <PageError
        url={tab.displayUrl ?? entry.url}
        message={tab.nativeError}
        onRetry={() => {
          useBrowserStore.getState().updateTab(tab.id, { nativeError: null });
          reload(tab.id);
        }}
      />
    );
  }
  return <div data-native-page={tab.id} className="size-full bg-background" />;
}

function LocalFile({ tab }: { tab: BrowserTab }) {
  const t = useT();
  const entry = currentEntry(tab);
  if (entry.kind !== "file") return null;
  const blob = browserFile(entry.fileId);
  if (!blob) {
    return <p className="m-auto text-sm text-muted-foreground">{t("browser.fileGone")}</p>;
  }
  return (
    <FileView
      blob={blob}
      name={entry.name}
      contentType={entry.contentType}
      plainText={entry.plainText}
      chatPage={entry.chatPage}
      scale={tab.zoom}
      tabId={tab.id}
      reloadNonce={tab.reloadKey}
      diff={entry.diff}
      place={placeOf(tab, useChatRuntimeStore.getState().incognito)}
    />
  );
}

function placeOf(tab: BrowserTab, temporary: boolean): { key: string; lasting: boolean } | undefined {
  const key = documentOf(tab);
  const entry = currentEntry(tab);
  const named = entry.kind === "web" || (entry.kind === "file" && Boolean(entry.openKey ?? tab.openKey));
  return key ? { key, lasting: named && !temporary } : undefined;
}

export const TabView = memo(function TabView({ tab, active }: { tab: BrowserTab; active: boolean }) {
  const entry = currentEntry(tab);
  const native = useNativeBrowser((state) => state.enabled);
  return (
    <div className={cn("absolute inset-0 flex min-h-0 flex-col", !active && "hidden")} aria-hidden={!active}>
      {entry.kind === "newtab" ? (
        <NewTabPage tabId={tab.id} web={isWebStart(entry)} />
      ) : entry.kind === "web" ? (
        native ? (
          <NativePage tab={tab} entry={entry} />
        ) : (
          <WebPage key={`${entryKey(entry)}:${tab.reloadKey}`} tab={tab} entry={entry} />
        )
      ) : entry.kind === "internal" ? (
        <InternalPageView page={entry.page} tabId={tab.id} active={active} />
      ) : entry.kind === "surface" ? (
        <SurfaceTabIdContext.Provider value={tab.id}>
          <SurfaceTabView entry={entry} active={active} />
        </SurfaceTabIdContext.Provider>
      ) : (
        <LocalFile key={entry.fileId} tab={tab} />
      )}
    </div>
  );
});
