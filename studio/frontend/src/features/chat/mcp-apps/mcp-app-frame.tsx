// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import {
  ApprovalActions,
  ApprovalCard,
  ApprovalDetails,
  ApprovalSentence,
  ApprovalWarning,
} from "@/components/approval-card";
import { Button } from "@/components/ui/button";
import { useTheme } from "@/features/settings/stores/theme-store";
import { apiUrl, isTauri } from "@/lib/api-base";
import { openLink } from "@/lib/open-link";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { isLookalikeHost, reviewInline } from "@/lib/review-text";
import { cn } from "@/lib/utils";
import { useT } from "@/i18n";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  type McpUiResource,
  callMcpUiTool,
  readMcpUiResource,
} from "../api/mcp-servers-api";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  type McpUiEnvelope,
  RESIZE_FALLBACK,
  bridgeShim,
  cspFrameQuery,
  newBridgeToken,
  toolApprovalScope,
  toolArgsForReview,
  toolResultParams,
  withBridgeShim,
} from "./mcp-ui";

const MAX_PENDING_TOOL_CALLS = 8;
// Each call can hold a server worker for a minute.
const MAX_IN_FLIGHT_SERVER_CALLS = 8;
const SERVER_METHODS = new Set(["tools/call", "resources/read"]);
const DEFAULT_HEIGHT = 320;
const MIN_HEIGHT = 120;
const MAX_HEIGHT = 900;
const INVALID_PARAMS = -32602;
const METHOD_NOT_FOUND = -32601;
const INTERNAL_ERROR = -32603;
const DECLINED = "The user declined to run this tool call.";

class RpcError extends Error {
  code: number;
  constructor(message: string, code = INTERNAL_ERROR) {
    super(message);
    this.code = code;
  }
}

function isHttpUrl(url: string): boolean {
  try {
    return /^https?:$/.test(new URL(url).protocol);
  } catch {
    return false;
  }
}

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

interface FrameScope {
  serverId: string;
  threadId?: string;
  sessionId?: string;
}

interface PendingToolCall {
  name: string;
  argsPreview: string;
  scope: string;
  toolKey: string;
  /** Opened in the Open click, so the browser sees a user gesture. */
  link?: string;
  decide: (allow: boolean, always: boolean) => void;
}

const clampHeight = (h: number) =>
  Math.min(Math.max(h, MIN_HEIGHT), MAX_HEIGHT);

// CSP is fixed at request time, so domains ride the URL; never the auth token.
function frameSrc(csp: McpUiResource["ui"]["csp"] | null): string {
  const query = cspFrameQuery(csp);
  return apiUrl(`/api/inference/mcp-app-frame${query ? `?${query}` : ""}`);
}

export interface McpAppFrameProps {
  /** Never taken from the widget. */
  serverId: string;
  serverName?: string;
  toolName: string;
  ui: McpUiEnvelope;
  argsText?: string;
  resultImages?: { data: string; mimeType: string }[];
  threadId?: string;
  sessionId?: string;
  className?: string;
}

export function McpAppFrame(props: McpAppFrameProps) {
  const { serverId, serverName, toolName, ui, threadId, sessionId, className } = props;
  const t = useT();
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const { resolved: theme } = useTheme();
  const [resource, setResource] = useState<
    (McpUiResource & { scope: FrameScope }) | null
  >(null);
  const [error, setError] = useState<string | null>(null);
  const [height, setHeight] = useState(DEFAULT_HEIGHT);
  const [pendingCalls, setPendingCalls] = useState<PendingToolCall[]>([]);
  const latest = useRef({ props, theme });
  latest.current = { props, theme };
  const pendingRef = useRef<PendingToolCall[]>([]);
  const answered = useRef(0);
  const scopeId = useId();
  const portRef = useRef<MessagePort | null>(null);
  const initializedRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    setResource(null);
    setError(null);
    readMcpUiResource(serverId, ui.resourceUri, { threadId, sessionId }).then(
      (loaded) =>
        !cancelled &&
        setResource({ ...loaded, scope: { serverId, threadId, sessionId } }),
      (err: unknown) =>
        !cancelled &&
        setError(err instanceof Error ? err.message : String(err)),
    );
    return () => {
      cancelled = true;
    };
  }, [serverId, ui.resourceUri, threadId, sessionId]);

  // One token per template, so a re-seed can't be replayed.
  const frame = useMemo(() => {
    const token = resource ? newBridgeToken() : null;
    if (!resource || !token) return null;
    const shim = bridgeShim(token, window.location.origin);
    const html = withBridgeShim(`${resource.text}\n${RESIZE_FALLBACK}`, shim);
    return {
      token,
      html,
      src: frameSrc(resource.ui?.csp),
      scope: resource.scope,
      fed: false,
    };
  }, [resource]);

  // Layout effect: the listener must be armed before the iframe's onLoad.
  useLayoutEffect(() => {
    const setQueue = (queue: PendingToolCall[]) => {
      pendingRef.current = queue;
      setPendingCalls(queue);
    };
    let viewOwnsSize = false;
    initializedRef.current = false;
    portRef.current?.close();
    portRef.current = null;
    setQueue([]);
    setHeight(DEFAULT_HEIGHT);
    if (!frame) return;

    const callTool = async (name: unknown, rawArgs: unknown) => {
      if (typeof name !== "string" || !name) {
        throw new RpcError("tools/call requires a tool name", INVALID_PARAMS);
      }
      const args = isObject(rawArgs) ? rawArgs : {};
      const { serverId, threadId, sessionId } = frame.scope;
      const scope = toolApprovalScope(sessionId, threadId);
      const toolKey = `mcp__${serverId}__${name}`;
      let connection = "";
      const send = (approved: boolean, approvedConnection?: string) =>
        callMcpUiTool(serverId, {
          tool_name: name,
          arguments: args,
          thread_id: threadId ?? null,
          session_id: sessionId ?? null,
          permission_mode: useChatRuntimeStore.getState().permissionMode,
          approved,
          connection: approvedConnection ?? null,
        }).then((res) => {
          connection = res.connection;
          return {
            content: res.content ?? [],
            ...(res.structured_content !== null
              ? { structuredContent: res.structured_content }
              : {}),
            isError: res.is_error,
            ...(res.meta ? { _meta: res.meta } : {}),
          };
        });
      const { alwaysAllowToolsBySession } = useChatRuntimeStore.getState();
      const grant = alwaysAllowToolsBySession.get(scope)?.get(toolKey);
      const alwaysAllowed = grant !== undefined;
      try {
        return await send(alwaysAllowed, grant);
      } catch (err) {
        if (!(err instanceof Error && err.message === "approval_required")) {
          throw err;
        }
      }
      if (pendingRef.current.length >= MAX_PENDING_TOOL_CALLS) {
        throw new RpcError("Too many tool requests are waiting");
      }
      const preview = toolArgsForReview(args);
      const [allow, always] = await new Promise<[boolean, boolean]>((done) =>
        setQueue([
          ...pendingRef.current,
          {
            name,
            argsPreview: preview,
            scope,
            toolKey,
            decide: (a, b) => done([a, b]),
          },
        ]),
      );
      const choiceVersion = useChatRuntimeStore.getState().chatPermissionChoiceVersion;
      if (!allow) {
        return { content: [{ type: "text", text: DECLINED }], isError: true };
      }
      const result = await send(true);
      // After the call: a failed press must not auto-approve later calls.
      const runtime = useChatRuntimeStore.getState();
      if (always && runtime.chatPermissionChoiceVersion === choiceVersion) {
        runtime.allowToolAlways(scope, toolKey, connection);
      }
      return result;
    };

    const request = async (method: string, params: Record<string, unknown>) => {
      const { theme: nowTheme } = latest.current;
      switch (method) {
        case "ui/initialize":
          return {
            protocolVersion: "2026-01-26",
            hostInfo: { name: "Unsloth", version: "1.0.0" },
            hostCapabilities: {
              openLinks: {},
              serverTools: { listChanged: false },
              serverResources: { listChanged: false },
              logging: {},
            },
            hostContext: {
              theme: nowTheme,
              displayMode: "inline",
              availableDisplayModes: ["inline"],
              containerDimensions: { maxHeight: MAX_HEIGHT },
              locale: navigator.language,
              timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone,
              platform: isTauri ? "desktop" : "web",
            },
          };
        case "tools/call":
          return callTool(params.name, params.arguments);
        case "resources/read": {
          if (typeof params.uri !== "string" || !params.uri) {
            throw new RpcError("resources/read requires a uri", INVALID_PARAMS);
          }
          const { serverId, threadId, sessionId } = frame.scope;
          const res = await readMcpUiResource(serverId, params.uri, {
            threadId,
            sessionId,
          });
          if (res.contents?.length) return { contents: res.contents };
          const body = res.blob ? { blob: res.blob } : { text: res.text };
          return {
            contents: [{ uri: res.uri, mimeType: res.mime_type, ...body }],
          };
        }
        case "ui/open-link": {
          const url = String(params.url);
          if (!isHttpUrl(url)) {
            throw new RpcError(
              "Only http(s) links can be opened",
              INVALID_PARAMS,
            );
          }
          if (pendingRef.current.length >= MAX_PENDING_TOOL_CALLS) {
            throw new RpcError("Too many requests are waiting");
          }
          // Widget is untrusted and Desktop has no popup blocker, so ask first.
          const opened = await new Promise<boolean>((done) =>
            setQueue([
              ...pendingRef.current,
              {
                name: url,
                argsPreview: "",
                scope: "",
                toolKey: "",
                link: url,
                decide: (allow) => done(allow),
              },
            ]),
          );
          return opened ? {} : { isError: true };
        }
        case "ui/request-display-mode":
          return { mode: "inline" };
        default:
          throw new RpcError(`Unsupported method: ${method}`, METHOD_NOT_FOUND);
      }
    };

    let inFlight = 0;
    const handler = (event: MessageEvent) => {
      // Reply on the port, never contentWindow: the window survives navigation.
      const port = event.target as MessagePort;
      const data = event.data;
      if (typeof data?.mcpAppHeight === "number") {
        if (!viewOwnsSize) setHeight(clampHeight(data.mcpAppHeight));
        return;
      }
      if (data?.jsonrpc !== "2.0" || typeof data.method !== "string") return;
      const params = isObject(data.params) ? data.params : {};
      const now = latest.current.props;
      if (data.id !== undefined) {
        const counted = SERVER_METHODS.has(data.method);
        let run: Promise<unknown>;
        if (counted && inFlight >= MAX_IN_FLIGHT_SERVER_CALLS) {
          run = Promise.reject(new RpcError("Too many requests in flight"));
        } else {
          run = request(data.method, params);
          if (counted) {
            inFlight += 1;
            run
              .finally(() => {
                inFlight -= 1;
              })
              .catch(() => {});
          }
        }
        run.then(
          (result) => port.postMessage({ jsonrpc: "2.0", id: data.id, result }),
          (err: unknown) =>
            port.postMessage({
              jsonrpc: "2.0",
              id: data.id,
              error: {
                code: err instanceof RpcError ? err.code : INTERNAL_ERROR,
                message: err instanceof Error ? err.message : String(err),
              },
            }),
        );
      } else if (data.method === "ui/notifications/initialized") {
        // Send nothing before initialized; tool-input precedes the result.
        initializedRef.current = true;
        let args: unknown = {};
        try {
          args = JSON.parse(now.argsText || "{}");
        } catch {
          // Streaming can leave argsText partial; send {}.
        }
        port.postMessage({
          jsonrpc: "2.0",
          method: "ui/notifications/tool-input",
          params: { arguments: isObject(args) ? args : {} },
        });
        port.postMessage({
          jsonrpc: "2.0",
          method: "ui/notifications/tool-result",
          params: toolResultParams(now.ui, now.resultImages),
        });
      } else if (
        data.method === "ui/notifications/size-changed" &&
        Number.isFinite(params.height)
      ) {
        viewOwnsSize = true;
        setHeight(clampHeight(params.height as number));
      } else if (data.method === "notifications/message") {
        const log = params.level === "error" ? console.error : console.info;
        log(`[mcp-app ${now.toolName}]`, params.text);
      }
    };

    // Only the token-checked handshake is read off the window.
    const onHandshake = (event: MessageEvent) => {
      const data = event.data;
      const port = event.ports[0];
      if (
        event.source !== iframeRef.current?.contentWindow ||
        event.origin !== "null" ||
        data?.__unslothMcpApp !== frame.token ||
        data.__unslothMcpAppPort !== true ||
        !port
      ) {
        return;
      }
      portRef.current?.close();
      portRef.current = port;
      initializedRef.current = false;
      setQueue([]);
      port.onmessage = handler;
    };
    window.addEventListener("message", onHandshake);
    return () => {
      window.removeEventListener("message", onHandshake);
      portRef.current?.close();
      portRef.current = null;
    };
  }, [frame]);

  useEffect(() => {
    if (!initializedRef.current) return;
    portRef.current?.postMessage({
      jsonrpc: "2.0",
      method: "ui/notifications/host-context-changed",
      params: { theme },
    });
  }, [theme]);

  const onLoad = () => {
    if (!frame || frame.fed) return;
    frame.fed = true;
    // Opaque origin needs a wildcard target.
    iframeRef.current?.contentWindow?.postMessage(
      { type: "unsloth:artifact-html", html: frame.html },
      "*",
    );
  };

  const failure =
    error ??
    (resource && !frame
      ? "this browser has no Web Crypto to isolate it with"
      : null);
  if (failure) {
    return (
      <div className="mt-2 rounded-lg border border-border bg-muted/30 px-3 py-2 text-ui-12p5 text-muted-foreground">
        Could not load this MCP app's interface: {failure}
      </div>
    );
  }
  if (!frame) {
    return (
      <div
        className="mt-2 animate-pulse rounded-xl border border-border bg-muted/30"
        style={{ height: MIN_HEIGHT }}
      />
    );
  }

  const asking = pendingCalls[0];
  const answer = (allow: boolean, always = false) => {
    if (!asking) return;
    const rest = pendingRef.current.filter((call) => call !== asking);
    pendingRef.current = rest;
    answered.current += 1;
    setPendingCalls(rest);
    if (allow && asking.link) openLink(asking.link);
    asking.decide(allow, always);
  };

  return (
    <>
      <iframe
        ref={iframeRef}
        src={frame.src}
        // No allow-same-origin or allow-downloads.
        sandbox="allow-scripts"
        referrerPolicy="no-referrer"
        onLoad={onLoad}
        style={{ height }}
        title={`${toolName} app`}
        className={cn(
          "mt-2 block w-full rounded-xl border border-border bg-background",
          className,
        )}
      />
      {asking ? (
        <ApprovalCard
          // New buttons for each request, so a held Enter can't answer the next one.
          key={answered.current}
          icon={<HugeiconsIcon icon={ConnectorPlugIcon} strokeWidth={1.75} />}
          context={reviewInline(serverName ?? serverId)}
          aside={pendingCalls.length > 1 ? t("approvalCard.moreWaiting", { count: pendingCalls.length - 1 }) : null}
          title={
            <ApprovalSentence
              id={asking.link ? "approvalCard.ask.link" : "approvalCard.ask.app"}
              values={{ host: asking.link ? new URL(asking.link).host : "", tool: asking.name }}
            />
          }
        >
          {asking.link || asking.argsPreview ? (
            <ApprovalDetails text={asking.link ?? asking.argsPreview} language={asking.link ? null : "json"} />
          ) : null}
          {asking.link && isLookalikeHost(new URL(asking.link).host) ? (
            <ApprovalWarning>{t("approvalCard.lookalike")}</ApprovalWarning>
          ) : null}
          <ApprovalActions>
            {asking.link ? null : (
              <Button
                size="sm"
                variant="outline"
                className="me-auto"
                aria-describedby={scopeId}
                onClick={() => answer(true, true)}
              >
                {t("networkRequest.always")}
              </Button>
            )}
            <div className="ms-auto flex flex-wrap items-center justify-end gap-2">
              <Button size="sm" variant="outline" onClick={() => answer(false)}>
                {t("networkRequest.deny")}
              </Button>
              <Button size="sm" variant="dark" onClick={() => answer(true)}>
                {t(asking.link ? "approvalCard.openLink" : "approvalCard.allowOnce")}
              </Button>
            </div>
          </ApprovalActions>
          {asking.link ? null : (
            <p id={scopeId} className="text-ui-12 text-muted-foreground">
              <ApprovalSentence id="approvalCard.always.widget" values={{ tool: asking.name }} />
            </p>
          )}
        </ApprovalCard>
      ) : null}
    </>
  );
}
