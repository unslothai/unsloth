// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { apiUrl, isTauri } from "@/lib/api-base";
import { openExternalLink } from "@/lib/open-link";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelConnectorSignIn,
  getConnectorSignIn,
  type SignInFlow,
  startConnectorSignIn,
} from "./api";
import {
  CONNECTOR_CALLBACK_PATH,
  isSafeAuthorizationUrl,
  signInErrorText,
} from "./connector-model";

export interface SignInState {
  flowId: string | null;
  status: "starting" | "waiting" | "finishing" | "connected" | "failed" | "cancelled";
  authorizationUrl: string | null;
  error: string | null;
  popupBlocked: boolean;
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
const CHANNEL = "unsloth-mcp-oauth";
const POPUP_WIDTH = 520;
const POPUP_HEIGHT = 720;

export function connectorCallbackUrl(): string {
  return new URL(apiUrl(CONNECTOR_CALLBACK_PATH), window.location.href).href;
}

function openPlaceholderPopup(): Window | null {
  if (isTauri) return null;
  const left = Math.max(0, window.screenX + (window.outerWidth - POPUP_WIDTH) / 2);
  const top = Math.max(0, window.screenY + (window.outerHeight - POPUP_HEIGHT) / 2);
  const popup = window.open(
    "about:blank",
    "unsloth-connector-sign-in",
    `popup=yes,width=${POPUP_WIDTH},height=${POPUP_HEIGHT},left=${Math.round(left)},top=${Math.round(top)}`,
  );
  if (!popup) return null;
  try {
    popup.document.title = "Signing in";
    popup.document.body.textContent = "Opening the sign-in page...";
  } catch {
    // already navigated cross-origin
  }
  return popup;
}

function isTerminal(status: SignInFlow["status"]): boolean {
  return status === "connected" || status === "failed" || status === "cancelled";
}

export function useConnectorSignIn(onFinished: (result: SignInResult) => void) {
  const [states, setStates] = useState<Record<string, SignInState>>({});
  const popups = useRef(new Map<string, Window>());
  const flows = useRef(new Map<string, string>());
  const timers = useRef(new Map<string, number>());
  const finished = useRef(onFinished);
  const pollRef = useRef<(serverId: string, flowId: string, delay?: number) => void>(() => undefined);
  const mounted = useRef(true);

  useEffect(() => {
    finished.current = onFinished;
  }, [onFinished]);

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
      if (popup && !popup.closed) popup.close();
    } catch {
      // the callback page closes itself
    }
  }, []);

  const serverIds = useRef(new Map<string, string>());

  const settle = useCallback(
    (serverId: string, flow: SignInFlow) => {
      stopPolling(serverId);
      flows.current.delete(serverId);
      if (flow.status === "connected") closePopup(serverId);
      const result: SignInResult = {
        key: serverId,
        serverId: flow.server_id || serverIds.current.get(serverId) || null,
        ok: flow.status === "connected",
        cancelled: flow.status === "cancelled",
        toolCount: flow.tool_count,
        error: flow.status === "failed" ? signInErrorText(flow.error) : null,
      };
      update(
        serverId,
        flow.status === "failed"
          ? {
              flowId: null,
              status: "failed",
              authorizationUrl: null,
              error: result.error,
              popupBlocked: false,
            }
          : null,
      );
      if (mounted.current) finished.current(result);
    },
    [closePopup, stopPolling, update],
  );

  const poll = useCallback(
    (serverId: string, flowId: string, delay = POLL_MS) => {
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
            if (!previous || previous.status === flow.status) return current;
            return { ...current, [serverId]: { ...previous, status: flow.status } };
          });
        } catch (error) {
          if (flows.current.get(serverId) !== flowId) return;
          settle(serverId, {
            flow_id: flowId,
            server_id: serverIds.current.get(serverId) ?? "",
            status: "failed",
            authorization_url: null,
            tool_count: null,
            error: error instanceof Error ? error.message : String(error),
          });
          return;
        }
        pollRef.current(serverId, flowId);
      }, delay);
      timers.current.set(serverId, timer);
    },
    [settle, stopPolling],
  );

  useEffect(() => {
    pollRef.current = poll;
  }, [poll]);

  useEffect(() => {
    mounted.current = true;
    const onSignal = (data: unknown) => {
      if (!data || typeof data !== "object") return;
      const message = data as { type?: unknown; flowId?: unknown };
      if (message.type !== CHANNEL || typeof message.flowId !== "string") return;
      for (const [serverId, flowId] of flows.current) {
        if (flowId === message.flowId) poll(serverId, flowId, 0);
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
    const allTimers = timers.current;
    return () => {
      mounted.current = false;
      channel?.close();
      window.removeEventListener("message", onMessage);
      for (const timer of allTimers.values()) window.clearTimeout(timer);
      allTimers.clear();
    };
  }, [poll]);

  const start = useCallback(
    async (
      serverId: string,
      options: { fresh?: boolean; create?: () => Promise<string> } = {},
    ) => {
      const popup = openPlaceholderPopup();
      if (popup) popups.current.set(serverId, popup);
      update(serverId, {
        flowId: null,
        status: "starting",
        authorizationUrl: null,
        error: null,
        popupBlocked: false,
      });
      let flow: SignInFlow;
      try {
        const target = options.create ? await options.create() : serverId;
        serverIds.current.set(serverId, target);
        flow = await startConnectorSignIn(
          target,
          connectorCallbackUrl(),
          options.fresh ?? false,
        );
      } catch (error) {
        closePopup(serverId);
        settle(serverId, {
          flow_id: "",
          server_id: serverIds.current.get(serverId) ?? "",
          status: "failed",
          authorization_url: null,
          tool_count: null,
          error: error instanceof Error ? error.message : String(error),
        });
        return;
      }
      if (isTerminal(flow.status)) {
        closePopup(serverId);
        settle(serverId, flow);
        return;
      }
      const url = flow.authorization_url;
      if (!isSafeAuthorizationUrl(url)) {
        closePopup(serverId);
        void cancelConnectorSignIn(flow.flow_id).catch(() => undefined);
        settle(serverId, {
          ...flow,
          status: "failed",
          error: "The sign-in page address was not valid.",
        });
        return;
      }
      flows.current.set(serverId, flow.flow_id);
      let blocked = false;
      if (isTauri) {
        openExternalLink(url);
      } else if (popup && !popup.closed) {
        popup.location.href = url;
      } else {
        blocked = true;
      }
      update(serverId, {
        flowId: flow.flow_id,
        status: "waiting",
        authorizationUrl: url,
        error: null,
        popupBlocked: blocked,
      });
      poll(serverId, flow.flow_id);
    },
    [closePopup, poll, settle, update],
  );

  const reopen = useCallback(
    (serverId: string) => {
      const url = states[serverId]?.authorizationUrl;
      if (!isSafeAuthorizationUrl(url)) return;
      if (isTauri) {
        openExternalLink(url);
        return;
      }
      const popup = window.open(
        url,
        "unsloth-connector-sign-in",
        `popup=yes,width=${POPUP_WIDTH},height=${POPUP_HEIGHT}`,
      );
      if (popup) {
        popups.current.set(serverId, popup);
        setStates((current) =>
          current[serverId]
            ? { ...current, [serverId]: { ...current[serverId], popupBlocked: false } }
            : current,
        );
      }
    },
    [states],
  );

  const cancel = useCallback(
    async (serverId: string) => {
      const flowId = flows.current.get(serverId);
      stopPolling(serverId);
      closePopup(serverId);
      flows.current.delete(serverId);
      if (flowId) await cancelConnectorSignIn(flowId).catch(() => undefined);
      update(serverId, null);
      finished.current({
        key: serverId,
        serverId: serverIds.current.get(serverId) ?? null,
        ok: false,
        cancelled: true,
        toolCount: null,
        error: null,
      });
    },
    [closePopup, stopPolling, update],
  );

  const dismiss = useCallback((serverId: string) => update(serverId, null), [update]);

  return { states, start, reopen, cancel, dismiss };
}
