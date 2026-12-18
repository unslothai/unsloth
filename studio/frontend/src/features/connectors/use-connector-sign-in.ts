// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { mcpErrorStatus } from "@/features/chat";
import { useT } from "@/i18n";
import { apiUrl, isTauri } from "@/lib/api-base";
import { openExternalLink } from "@/lib/open-link";
import { useCallback, useEffect, useRef, useState } from "react";
import { cancelConnectorSignIn, getConnectorSignIn, type SignInFlow, startConnectorSignIn } from "./api";
import { CONNECTOR_CALLBACK_PATH, isSafeAuthorizationUrl } from "./connector-model";

export interface SignInState {
  flowId: string | null;
  status: SignInFlow["status"];
  authorizationUrl: string | null;
  error: string | null;
  popupBlocked: boolean;
  dropboxCodeRequired?: boolean;
  needsClient?: boolean;
  target?: string;
}

export interface SignInResult {
  key: string;
  serverId: string | null;
  ok: boolean;
  cancelled: boolean;
  toolCount: number | null;
  error: string | null;
}

const POLL_MS = 1000;
const MAX_POLL_BACKOFF_MS = 15_000;
// The backend's SIGN_IN_WINDOW_SECONDS.
const SIGN_IN_WINDOW_MS = 15 * 60 * 1000;
const CHANNEL = "unsloth-mcp-oauth";
const POPUP_WIDTH = 520;
const POPUP_HEIGHT = 720;

export function connectorCallbackUrl(): string {
  return new URL(apiUrl(CONNECTOR_CALLBACK_PATH), window.location.href).href;
}

interface SignInAttempt {
  target?: string;
  deadline?: number;
  connectorId?: string;
}

interface SignInPopup {
  window: Window;
  frame?: HTMLIFrameElement;
  custom: boolean;
}

function openPlaceholderPopup(title: string, connectorId?: string): SignInPopup | null {
  if (isTauri) return null;
  const left = Math.max(0, window.screenX + (window.outerWidth - POPUP_WIDTH) / 2);
  const top = Math.max(0, window.screenY + (window.outerHeight - POPUP_HEIGHT) / 2);
  // Chromium cannot close a cross-origin popup after its opener has been severed.
  // For Notion and custom apps keep an empty sandbox as the opener. The popup inherits the
  // sandbox, including the prohibition on navigating the Studio tab.
  let frame: HTMLIFrameElement | undefined;
  const custom = connectorId === "custom";
  if (custom || connectorId === "notion") {
    frame = document.createElement("iframe");
    frame.hidden = true;
    frame.setAttribute("sandbox", "allow-popups allow-scripts allow-same-origin allow-forms");
    document.body.appendChild(frame);
  }
  const owner = frame ? frame.contentWindow : window;
  const popup = owner?.open(
    "about:blank",
    "_blank",
    `popup=yes,width=${POPUP_WIDTH},height=${POPUP_HEIGHT},left=${Math.round(left)},top=${Math.round(top)}`,
  );
  if (!popup) {
    frame?.remove();
    return null;
  }
  if (!frame) popup.opener = null;
  popup.document.title = title;
  popup.document.body.textContent = title;
  return { window: popup, frame, custom };
}

function navigatePopup(popup: SignInPopup, url: string): void {
  const target = new URL(url);
  if (!popup.custom && (target.origin !== "https://mcp.notion.com" || target.pathname !== "/authorize")) {
    popup.window.opener = null;
  }
  popup.window.location.href = url;
}

function isTerminal(status: SignInFlow["status"]): boolean {
  return status === "connected" || status === "failed" || status === "cancelled";
}

function failedFlow(flowId: string, serverId: string | undefined, error: unknown): SignInFlow {
  const message = error instanceof Error ? error.message : String(error);
  return { flow_id: flowId, server_id: serverId ?? "", status: "failed", authorization_url: null, tool_count: null, error: message };
}

function cancelledResult(key: string, serverId: string): SignInResult {
  return { key, serverId, ok: false, cancelled: true, toolCount: null, error: null };
}

export function useConnectorSignIn(onFinished: (result: SignInResult) => void) {
  const t = useT();
  const tRef = useRef(t);
  const [states, setStates] = useState<Record<string, SignInState>>({});
  const popups = useRef(new Map<string, SignInPopup>());
  const flows = useRef(new Map<string, string>());
  const timers = useRef(new Map<string, number>());
  const finished = useRef(onFinished);
  const pollRef = useRef<(serverId: string, flowId: string, delay?: number, failures?: number) => void>(
    () => undefined,
  );
  const mounted = useRef(true);

  const update = useCallback((serverId: string, next: SignInState | null) => {
    if (!mounted.current) return;
    setStates((current) => {
      const copy = { ...current };
      if (next === null) delete copy[serverId];
      else copy[serverId] = next;
      return copy;
    });
  }, []);

  const stopPolling = useCallback((serverId: string) => {
    const timer = timers.current.get(serverId);
    if (timer !== undefined) window.clearTimeout(timer);
    timers.current.delete(serverId);
  }, []);

  const closePopup = useCallback((serverId: string) => {
    const popup = popups.current.get(serverId);
    popups.current.delete(serverId);
    try {
      if (popup && !popup.window.closed) popup.window.close();
    } catch {
      // the callback page closes itself
    } finally {
      popup?.frame?.remove();
    }
  }, []);

  const attempts = useRef(new Map<string, SignInAttempt>());

  const settle = useCallback(
    (serverId: string, flow: SignInFlow) => {
      stopPolling(serverId);
      flows.current.delete(serverId);
      closePopup(serverId);
      const attempt = attempts.current.get(serverId);
      attempts.current.delete(serverId);
      const result: SignInResult = {
        key: serverId,
        serverId: flow.server_id || attempt?.target || null,
        ok: flow.status === "connected",
        cancelled: flow.status === "cancelled",
        toolCount: flow.tool_count,
        error: flow.status === "failed" ? (flow.error?.trim() || tRef.current("settings.connectors.failed")) : null,
      };
      update(
        serverId,
        flow.status === "failed"
          ? {
              flowId: null, status: "failed", authorizationUrl: null, error: result.error, popupBlocked: false,
              needsClient: flow.needs_client,
            }
          : null,
      );
      if (mounted.current) finished.current(result);
    },
    [closePopup, stopPolling, update],
  );

  const poll = useCallback(
    (serverId: string, flowId: string, delay = POLL_MS, failures = 0) => {
      stopPolling(serverId);
      const timer = window.setTimeout(async () => {
        if (flows.current.get(serverId) !== flowId) return;
        try {
          const flow = await getConnectorSignIn(flowId);
          if (flows.current.get(serverId) !== flowId) return;
          if (isTerminal(flow.status)) {
            settle(serverId, flow);
            return;
          }
          setStates((current) => {
            const previous = current[serverId];
            if (!previous) return current;
            const url = flow.status === "waiting" && isSafeAuthorizationUrl(flow.authorization_url)
              ? flow.authorization_url
              : previous.authorizationUrl;
            if (previous.status === flow.status && previous.authorizationUrl === url) return current;
            return { ...current, [serverId]: { ...previous, status: flow.status, authorizationUrl: url } };
          });
        } catch (error) {
          if (flows.current.get(serverId) !== flowId) return;
          const deadline = attempts.current.get(serverId)?.deadline ?? 0;
          if (mcpErrorStatus(error) !== 404 && Date.now() < deadline) {
            const backoff = Math.min(POLL_MS * 2 ** (failures + 1), MAX_POLL_BACKOFF_MS);
            pollRef.current(serverId, flowId, backoff, failures + 1);
            return;
          }
          void cancelConnectorSignIn(flowId).catch(() => undefined);
          settle(serverId, failedFlow(flowId, attempts.current.get(serverId)?.target, error));
          return;
        }
        pollRef.current(serverId, flowId);
      }, delay);
      timers.current.set(serverId, timer);
    },
    [settle, stopPolling],
  );

  useEffect(() => {
    finished.current = onFinished;
    tRef.current = t;
    pollRef.current = poll;
  });

  const cancel = useCallback(
    async (key: string) => {
      const attempt = attempts.current.get(key);
      const flowId = flows.current.get(key);
      attempts.current.delete(key);
      stopPolling(key);
      closePopup(key);
      flows.current.delete(key);
      update(key, null);
      if (flowId) await cancelConnectorSignIn(flowId).catch(() => undefined);
      if (attempt?.target) finished.current(cancelledResult(key, attempt.target));
    },
    [closePopup, stopPolling, update],
  );

  useEffect(() => {
    const onSignal = (data: unknown) => {
      if (!data || typeof data !== "object") return;
      const message = data as { type?: unknown; flowId?: unknown };
      if (message.type !== CHANNEL || typeof message.flowId !== "string") return;
      for (const [serverId, flowId] of flows.current) {
        if (flowId === message.flowId) pollRef.current(serverId, flowId, 0);
      }
    };
    let channel: BroadcastChannel | null = null;
    try {
      channel = new BroadcastChannel(CHANNEL);
      channel.onmessage = (event) => onSignal(event.data);
    } catch {
      channel = null;
    }
    const onMessage = (event: MessageEvent) => {
      if (event.origin === window.location.origin) onSignal(event.data);
    };
    window.addEventListener("message", onMessage);
    return () => {
      channel?.close();
      window.removeEventListener("message", onMessage);
    };
  }, []);

  useEffect(() => {
    mounted.current = true;
    const allTimers = timers.current;
    const active = attempts.current;
    return () => {
      for (const key of active.keys()) void cancel(key);
      mounted.current = false;
      for (const timer of allTimers.values()) window.clearTimeout(timer);
      allTimers.clear();
    };
  }, [cancel]);

  const start = useCallback(
    async (serverId: string, options: { connectorId?: string; fresh?: boolean; edits?: Record<string, unknown>; create?: () => Promise<string> } = {}) => {
      if (attempts.current.has(serverId)) return;
      const attempt: SignInAttempt = { connectorId: options.connectorId };
      attempts.current.set(serverId, attempt);
      const popup = openPlaceholderPopup(tRef.current("settings.connectors.signingIn"), attempt.connectorId);
      if (popup) popups.current.set(serverId, popup);
      update(serverId, { flowId: null, status: "starting", authorizationUrl: null, error: null, popupBlocked: false });
      let flow: SignInFlow;
      try {
        const target = options.create ? await options.create() : serverId;
        if (attempts.current.get(serverId) !== attempt) {
          finished.current(cancelledResult(serverId, target));
          return;
        }
        attempt.target = target;
        if (target !== serverId) {
          setStates((current) =>
            current[serverId] ? { ...current, [serverId]: { ...current[serverId], target } } : current,
          );
        }
        flow = await startConnectorSignIn(target, connectorCallbackUrl(), options.fresh ?? false, options.edits);
        if (attempts.current.get(serverId) !== attempt) {
          await cancelConnectorSignIn(flow.flow_id).catch(() => undefined);
          return;
        }
      } catch (error) {
        if (attempts.current.get(serverId) !== attempt) return;
        settle(serverId, failedFlow("", attempt.target, error));
        return;
      }
      if (isTerminal(flow.status)) {
        settle(serverId, flow);
        return;
      }
      const url = flow.authorization_url;
      if (!isSafeAuthorizationUrl(url)) {
        void cancelConnectorSignIn(flow.flow_id).catch(() => undefined);
        settle(serverId, { ...flow, status: "failed", error: tRef.current("settings.connectors.failed") });
        return;
      }
      attempt.deadline = Date.now() + SIGN_IN_WINDOW_MS;
      flows.current.set(serverId, flow.flow_id);
      let blocked = false;
      if (isTauri) {
        openExternalLink(url);
      } else if (popup && !popup.window.closed) {
        navigatePopup(popup, url);
      } else {
        blocked = true;
      }
      update(serverId, {
        flowId: flow.flow_id, status: "waiting", authorizationUrl: url, error: null, popupBlocked: blocked, target: attempt.target,
        dropboxCodeRequired: flow.dropbox_code_required,
      });
      poll(serverId, flow.flow_id);
    },
    [poll, settle, update],
  );

  const reopen = useCallback(
    (serverId: string) => {
      const url = states[serverId]?.authorizationUrl;
      if (!isSafeAuthorizationUrl(url)) return;
      if (isTauri) {
        openExternalLink(url);
        return;
      }
      const previous = popups.current.get(serverId);
      if (previous?.frame && !previous.window.closed) {
        previous.window.focus();
        return;
      }
      closePopup(serverId);
      // A blocked first attempt has no popup or frame to recover this from.
      const popup = openPlaceholderPopup(
        tRef.current("settings.connectors.signingIn"),
        attempts.current.get(serverId)?.connectorId,
      );
      if (popup) {
        navigatePopup(popup, url);
        popups.current.set(serverId, popup);
        setStates((current) =>
          current[serverId] ? { ...current, [serverId]: { ...current[serverId], popupBlocked: false } } : current,
        );
      }
    },
    [closePopup, states],
  );

  return { states, start, reopen, cancel };
}
