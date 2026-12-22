// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// register after browser-store-resolver.mjs and route Tauri calls through globalThis.nativeViewCall;
// events reach globalThis.nativeViewListener, nativeViewGranted answers local grants and nativeViewCloseLocal is the views' closer, toasts and recorded downloads land in globalThis.nativeViewSeen, visits in globalThis.nativeViewVisits
const stub = (source) => `data:text/javascript,${encodeURIComponent(source)}`;

const STUBS = {
  "@tauri-apps/api/event": stub(
    "export const listen = async (_name, callback) => { globalThis.nativeViewListener = callback; return () => {}; };",
  ),
  "@/i18n": stub(
    "export const getLocale = () => 'en'; export const translate = (key) => key;",
  ),
  "@/lib/open-link": stub("export const openExternalLink = () => {};"),
  "@/features/settings/lib/interface-scale-runtime": stub(
    "export const getAppliedInterfaceZoom = () => globalThis.nativeViewZoom ?? 1;" +
      " export const subscribeAppliedInterfaceZoom = (listener) => { globalThis.nativeViewZoomChanged = listener; return () => {}; };",
  ),
  "@/lib/toast": stub(`
    const seen = (level) => (message) => void (globalThis.nativeViewSeen ??= []).push({ level, message });
    export const toast = Object.assign(seen("info"), { success: seen("success"), error: seen("error"), warning: seen("warning") });
  `),
  "./native-support": stub(`
    export const useNativeBrowser = { getState: () => ({ enabled: true }) };
    export const callNative = (command, args) => globalThis.nativeViewCall(command, args);
    export const nativeClearing = () => false;
    export const onNativeViewsClosed = (callback) => { globalThis.nativeViewsClosed = callback; return () => {}; };
    export const clearNativeBrowsingData = async () => {};
    export const localOriginGranted = (tabId, url) => Boolean(globalThis.nativeViewGranted?.(tabId, url));
    export const reopenedTabReady = () => globalThis.nativeViewReady;
    export const setLocalViewCloser = (close) => { globalThis.nativeViewCloseLocal = close; };
  `),
  "./favicon": stub("export const proxiedFavicon = async () => null;"),
  "./download-activity": stub(`
    const buttons = () => (globalThis.nativeViewDownloadsButton ? 1 : 0);
    const active = {};
    const log = (call, key) => void (globalThis.nativeViewActivity ??= []).push(call + " " + key);
    export const useDownloadActivity = { getState: () => ({ buttons: buttons(), active: { ...active } }) };
    export const beginDownload = (key, name) => (log("begin", key), (active[key] = name));
    export const abandonDownload = (key) => (log("abandon", key), delete active[key]);
    export const finishDownload = (key) => (log("finish", key), delete active[key], buttons() > 0);
  `),
  // globalThis.nativeViewDecide runs inside the decide call, as the app's events can.
  "./native-downloads": stub(
    "export const decideNativeDownload = async (...args) => { globalThis.nativeViewDecide?.(...args); };",
  ),
  "./download-approval-queue": stub(
    "export const approveDownload = async () => Boolean(globalThis.nativeViewApprove);" +
      " export const approveChosenDownload = async () => Boolean(globalThis.nativeViewApprove);" +
      " export const downloadSiteOf = () => '';",
  ),
  "./history-store": stub(
    "const seen = (entry, temporary) => void (globalThis.nativeViewSeen ??= []).push(temporary ? { ...entry, temporary } : entry);" +
      " export const useBrowserHistoryStore = { getState: () => ({" +
      " retitleVisit: (url, title) => { const page = url.split('#')[0]; const titles = (globalThis.nativeViewTitles ??= new Map()); return titles.has(page) && Boolean(titles.set(page, title)); }," +
      " recordVisit: (url, title, temporary) => { (globalThis.nativeViewTitles ??= new Map()).set(url.split('#')[0], title); (globalThis.nativeViewVisits ??= []).push({ url, temporary: Boolean(temporary) }); }," +
      " recordDownload: (item, temporary) => seen({ level: 'history', message: item.nativeId }, temporary) }) };",
  ),
};

export function resolve(specifier, context, next) {
  if (STUBS[specifier]) return { url: STUBS[specifier], shortCircuit: true };
  return next(specifier, context);
}
