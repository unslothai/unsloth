// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { browserFrameUrl, type PageResponse, requestForPage } from "./api";
import { type AnnotateEvent, type FrameMessage, type WebAnchor, parseFrameMessage, userActionGate } from "./frame-message";
import type { PageBlock } from "./blocklists";
import { pageRequests } from "./page-requests";
import { type ScrollPosition, useBrowserStore } from "./store";
import {
  onPageStorageClear,
  onPageStorageWrite,
  type PageStorageArea,
  pageOrigin,
  readPageStorage,
  writePageStorage,
} from "./page-storage";

export type { FrameMessage };

let loadCounter = 0;

const frames = new Map<string, HTMLIFrameElement>();
const frameListeners = new Set<() => void>();
const subscribeFrames = (listener: () => void) => {
  frameListeners.add(listener);
  return () => { frameListeners.delete(listener); };
};

export function useFrameAvailable(tabId: string | null): boolean {
  return useSyncExternalStore(subscribeFrames, () => !!tabId && frames.has(tabId), () => false);
}

export type MarkNumber = [id: number, number: number, saved?: WebAnchor | null];

export type FrameCommand =
  | { command: "find"; query: string }
  | { command: "findStep"; delta: -1 | 1 }
  | { command: "snapshot" }
  | { command: "go"; delta: -1 | 1 }
  | { command: "zoom"; value: number }
  | { command: "mute"; on: boolean }
  | { command: "pause"; on: boolean }
  | { command: "clearStorage" }
  | {
      command: "storageSync";
      area: PageStorageArea;
      key: string | null;
      value: string | null;
      url: string | null;
      own: boolean;
      seq: number | null;
      refused: boolean;
    }
  | { command: "annotateInstall"; code: string; numbers?: MarkNumber[] }
  | { command: "annotate"; on: boolean; color?: string }
  | { command: "annotateForget"; id: number }
  | { command: "annotateNumbers"; numbers: MarkNumber[] }
  | { command: "agent"; id: string; op: Record<string, unknown>; code?: string }
  | ({ command: "response"; id: string } & (({ ok: true } & PageResponse) | { ok: false }));

type AgentReply = { installed: boolean; result: Record<string, unknown> | null };
const agentRequests = new Map<string, (reply: AgentReply | null) => void>();
let agentCounter = 0;

export function requestFrameAgent(
  tabId: string,
  op: Record<string, unknown>,
  code?: string,
  timeoutMs = 5000,
): Promise<AgentReply | null> {
  return new Promise((resolve) => {
    // Not randomUUID: Studio on a LAN address is not a secure context.
    const id = `a${++agentCounter}-${Math.random().toString(36).slice(2)}`;
    const finish = (reply: AgentReply | null) => {
      clearTimeout(timer);
      agentRequests.delete(id);
      resolve(reply);
    };
    const timer = setTimeout(() => finish(null), timeoutMs);
    agentRequests.set(id, finish);
    if (!sendFrameCommand(tabId, { command: "agent", id, op, ...(code ? { code } : {}) })) finish(null);
  });
}

const annotateListeners = new Map<string, (event: AnnotateEvent) => void>();

export function onFrameAnnotate(tabId: string, listener: (event: AnnotateEvent) => void): () => void {
  annotateListeners.set(tabId, listener);
  return () => {
    if (annotateListeners.get(tabId) === listener) annotateListeners.delete(tabId);
  };
}

export function registerArtifactFrame(tabId: string, frame: HTMLIFrameElement): () => void {
  frames.set(tabId, frame);
  for (const notify of frameListeners) notify();
  const listener = (event: MessageEvent) => {
    if (event.source !== frame.contentWindow || event.origin !== "null") return;
    const message = parseFrameMessage(event.data);
    if (message?.type === "annotate") annotateListeners.get(tabId)?.(message.event);
    else if (message?.type === "agent") agentRequests.get(message.id)?.({ installed: message.installed, result: message.result });
  };
  window.addEventListener("message", listener);
  return () => {
    window.removeEventListener("message", listener);
    if (frames.get(tabId) === frame) {
      frames.delete(tabId);
      for (const notify of frameListeners) notify();
    }
  };
}

export function frameScale(tabId: string): number {
  const frame = frames.get(tabId);
  return frame?.offsetWidth ? frame.getBoundingClientRect().width / frame.offsetWidth : 1;
}

const snapshotRequests = new Map<string, (html: string | null) => void>();

export function requestFrameSnapshot(tabId: string): Promise<string | null> {
  return new Promise((resolve) => {
    snapshotRequests.get(tabId)?.(null);
    const finish = (html: string | null) => {
      clearTimeout(timer);
      if (snapshotRequests.get(tabId) === finish) snapshotRequests.delete(tabId);
      resolve(html);
    };
    const timer = setTimeout(() => finish(null), 5000);
    snapshotRequests.set(tabId, finish);
    if (!sendFrameCommand(tabId, { command: "snapshot" })) finish(null);
  });
}

export function frameRect(tabId: string): DOMRect | null {
  return frames.get(tabId)?.getBoundingClientRect() ?? null;
}

export function sendFrameCommand(tabId: string, command: FrameCommand): boolean {
  const target = frames.get(tabId)?.contentWindow;
  if (!target) return false;
  target.postMessage({ type: "unsloth:browser-command", ...command }, "*");
  return true;
}

/** Without userActivation, focus opens a tab but never the system browser. */
function userActive(frame: HTMLIFrameElement, message: FrameMessage): boolean {
  if (document.activeElement !== frame) return false;
  const active = navigator.userActivation?.isActive;
  return active ?? message.type !== "external";
}

/** Opaque-origin sandbox: the page can't reach Studio's storage or API. */
export function PageFrame({
  html,
  url,
  base,
  ownBase = false,
  anyOrigin = false,
  siteCookies = false,
  block,
  refresh,
  title,
  tabId,
  zoom = 1,
  muted = false,
  scroll,
  onMessage,
}: {
  tabId: string;
  zoom?: number;
  muted?: boolean;
  scroll?: ScrollPosition;
  html: string;
  url: string | null;
  base: string | null;
  ownBase?: boolean;
  anyOrigin?: boolean;
  siteCookies?: boolean;
  block?: PageBlock | null;
  refresh?: { delay: number; url: string } | null;
  title: string;
  onMessage: (message: FrameMessage) => void;
}) {
  const frameRef = useRef<HTMLIFrameElement | null>(null);
  const onMessageRef = useRef(onMessage);
  const tabIdRef = useRef(tabId);
  const urlRef = useRef(url);
  useEffect(() => {
    onMessageRef.current = onMessage;
    tabIdRef.current = tabId;
    urlRef.current = url;
  });
  const [loadId] = useState(() => String(++loadCounter));
  // Fixed per frame from the loaded address, never from what the page says.
  const [origin] = useState(() => pageOrigin(url));
  const postedRef = useRef(false);

  useEffect(() => {
    let loaded = false;
    let left = false;
    const userAction = userActionGate();
    const requests = pageRequests(
      requestForPage,
      (id, answer) => {
        const command: FrameCommand = answer ? { command: "response", id, ok: true, ...answer } : { command: "response", id, ok: false };
        frameRef.current?.contentWindow?.postMessage({ type: "unsloth:browser-command", ...command }, "*", answer ? [answer.body] : []);
      },
      () => urlRef.current,
    );
    const listener = (event: MessageEvent) => {
      const frame = frameRef.current;
      if (!frame || event.source !== frame.contentWindow) return;
      let message = parseFrameMessage(event.data);
      if (!message) return;
      if (message.type === "request") {
        requests.request(message.id, message.request);
        return;
      }
      if (message.type === "requestAbort") {
        requests.abort(message.id);
        return;
      }
      if (message.type === "annotate") {
        annotateListeners.get(tabIdRef.current)?.(message.event);
        return;
      }
      if (message.type === "snapshot") {
        snapshotRequests.get(tabIdRef.current)?.(message.html);
        return;
      }
      if (message.type === "agent") {
        agentRequests.get(message.id)?.({ installed: message.installed, result: message.result });
        return;
      }
      if (message.type === "storage") {
        if (origin) writePageStorage(
            origin,
            tabIdRef.current,
            message.area,
            message.key,
            message.value,
            frame,
            message.url,
            message.seq,
            message.sameSite,
          );
        return;
      }
      if (message.type === "typed" && left) return;
      message = userAction(message, userActive(frame, message), performance.now());
      if (!message) return;
      if (message.type === "loaded") {
        if (loaded) message = { type: "title", title: message.title };
        loaded = true;
      } else if ((message.type === "navigate" && !message.newTab) || message.type === "reload") {
        if (left) return;
        left = true;
        // An unrequested redirect replaces this page, as browsers keep it off Back.
        if (message.type === "navigate" && !userActive(frame, message)) message = { ...message, replace: true };
      } else if (message.type === "back" || message.type === "forward") {
        // At the first or last history entry nothing moves, so the frame has not left.
        const tab = useBrowserStore.getState().tabs.find((candidate) => candidate.id === tabIdRef.current);
        if (left || !tab?.history[tab.index + (message.type === "back" ? -1 : 1)]) return;
        left = true;
      }
      onMessageRef.current(message);
    };
    window.addEventListener("message", listener);
    const stopClearing = onPageStorageClear(() => sendFrameCommand(tabIdRef.current, { command: "clearStorage" }));
    // sessionStorage is per tab, which shows one page.
    const stopSyncing = onPageStorageWrite(({ origin: site, area, key, value, requested, from, url, seq }) => {
      const target = frameRef.current;
      if (!target || site !== origin || area === "session") return;
      const own = from === target;
      // The writer hears back too, so racing pages settle on the store's value; a refused value stays in its page.
      const command: FrameCommand = {
        command: "storageSync",
        area,
        key,
        value,
        url: url ?? null,
        own,
        seq: own ? (seq ?? null) : null,
        refused: own && value !== requested,
      };
      target.contentWindow?.postMessage({ type: "unsloth:browser-command", ...command }, "*");
    });
    return () => {
      window.removeEventListener("message", listener);
      stopClearing();
      stopSyncing();
      requests.stop();
      onMessageRef.current({ type: "typed", reset: true });
    };
  }, [origin]);

  useEffect(() => {
    const frame = frameRef.current;
    if (!frame) return;
    frames.set(tabId, frame);
    for (const notify of frameListeners) notify();
    return () => {
      if (frames.get(tabId) === frame) {
        frames.delete(tabId);
        for (const notify of frameListeners) notify();
      }
    };
  }, [tabId]);

  const zoomRef = useRef(zoom);
  useEffect(() => {
    if (zoomRef.current === zoom) return;
    zoomRef.current = zoom;
    if (postedRef.current) sendFrameCommand(tabId, { command: "zoom", value: zoom });
  }, [tabId, zoom]);

  const mutedRef = useRef(muted);
  useEffect(() => {
    if (mutedRef.current === muted) return;
    mutedRef.current = muted;
    if (postedRef.current) sendFrameCommand(tabId, { command: "mute", on: muted });
  }, [tabId, muted]);

  return (
    <iframe
      ref={frameRef}
      title={title}
      src={browserFrameUrl(loadId)}
      sandbox="allow-scripts allow-forms"
      allow="clipboard-write"
      allowFullScreen
      referrerPolicy="no-referrer"
      className="size-full border-0 bg-white"
      onLoad={() => {
        if (postedRef.current) return;
        postedRef.current = true;
        frameRef.current?.contentWindow?.postMessage(
          {
            type: "unsloth:browser-html",
            html,
            url,
            base,
            ownBase,
            anyOrigin,
            siteCookies,
            block: block ?? null,
            refresh: refresh ?? null,
            zoom: zoomRef.current,
            muted: mutedRef.current,
            scroll: scroll ?? null,
            storage: origin ? readPageStorage(origin, tabId) : null,
          },
          "*",
        );
      }}
    />
  );
}
