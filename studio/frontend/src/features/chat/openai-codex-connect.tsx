// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { UsageProgress } from "@/components/ui/progress";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { openExternalLink } from "@/lib/open-link";
import { useEffect, useRef, useState } from "react";
import {
  cancelCodexOAuthFlow,
  completeCodexOAuth,
  disconnectCodexOAuth,
  fetchCodexUsage,
  type CodexUsageWindow,
  getCodexOAuthFlow,
  startCodexOAuth,
  type CodexOAuthFlow,
  type ProviderAuthStatus,
} from "./api/providers-api";
import { SubscriptionConnectionSection } from "./subscription-connection-section";

export function isTrustedCodexAuthUrl(raw: string): boolean {
  try {
    const url = new URL(raw);
    return (
      url.origin === "https://auth.openai.com" &&
      (url.pathname === "/oauth/authorize" || url.pathname === "/codex/device") &&
      url.username === "" &&
      url.password === ""
    );
  } catch {
    return false;
  }
}

interface Props {
  providerId: string | null;
  authStatus?: ProviderAuthStatus;
  onChanged: () => void | Promise<void>;
  ensureProvider?: () => Promise<string>;
  initialFlow?: CodexOAuthFlow | null;
}

export function OpenAICodexConnect({
  providerId,
  authStatus,
  onChanged,
  ensureProvider,
  initialFlow = null,
}: Props) {
  const [flow, setFlow] = useState<CodexOAuthFlow | null>(initialFlow);
  useTimeFormat();
  const [callbackUrl, setCallbackUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const [activeProviderId, setActiveProviderId] = useState(providerId);
  const [locallyDisconnected, setLocallyDisconnected] = useState(false);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    if (providerId) setActiveProviderId(providerId);
  }, [providerId]);
  useEffect(() => {
    if (!flow || flow.status !== "pending" || !activeProviderId) return;
    const delay = flow.method === "device" ? 2500 : 1500;
    const timer = window.setInterval(() => {
      if (Date.now() >= flow.expires_at * 1000) {
        setFlow((current) => current ? {
          ...current,
          status: "error",
          message: "Authorization expired. Start a new connection.",
        } : current);
        setError("Authorization expired. Start a new connection.");
        return;
      }
      void getCodexOAuthFlow(activeProviderId, flow.flow_id)
        .then((next) => {
          if (!mounted.current) return;
          setFlow(next);
          if (next.status === "connected") void onChanged();
          if (next.status === "error") setError(next.message || "Authorization failed.");
        })
        .catch((cause) => mounted.current && setError(cause instanceof Error ? cause.message : "Authorization failed."));
    }, delay);
    return () => window.clearInterval(timer);
  }, [flow, activeProviderId, onChanged]);

  async function start(method: "browser" | "device") {
    setBusy(true);
    setError("");

    setLocallyDisconnected(false);
    try {
      const resolvedProviderId = activeProviderId ?? await ensureProvider?.();
      if (!resolvedProviderId) {
        throw new Error("Could not create the ChatGPT connection.");
      }
      setActiveProviderId(resolvedProviderId);
      const next = await startCodexOAuth(resolvedProviderId, method);
      setFlow(next);
      const url = next.authorization_url || next.verification_url;
      if (url) {
        if (!isTrustedCodexAuthUrl(url)) throw new Error("The authorization URL was not trusted.");
        // Sign-in needs provider cookies, which the browser panel does not keep.
        openExternalLink(url);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Authorization failed.");
    } finally {
      setBusy(false);
    }
  }

  async function complete() {
    if (!flow || !activeProviderId || !callbackUrl.trim()) return;
    setBusy(true);
    setError("");
    try {
      const next = await completeCodexOAuth(activeProviderId, flow.flow_id, callbackUrl.trim());
      setFlow(next);

      setLocallyDisconnected(false);
      setCallbackUrl("");
      await onChanged();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Authorization failed.");
    } finally {
      setBusy(false);
    }
  }
  async function cancel() {
    if (!flow || !activeProviderId || flow.status !== "pending") return;
    setBusy(true);
    setError("");
    try {
      await cancelCodexOAuthFlow(activeProviderId, flow.flow_id);
      setFlow({ ...flow, status: "cancelled", message: "Authorization cancelled." });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Cancellation failed.");
    } finally {
      setBusy(false);
    }
  }



  async function disconnect() {
    if (!activeProviderId) return;
    setBusy(true);
    setError("");
    try {
      await disconnectCodexOAuth(activeProviderId);
      setFlow(null);

      setLocallyDisconnected(true);
      await onChanged();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Disconnect failed.");
    } finally {
      setBusy(false);
    }
  }

  const connected =
    !locallyDisconnected &&
    (authStatus === "connected" || flow?.status === "connected");

  const visibleError = error || (flow?.status === "error" ? flow.message || "Authorization failed." : "");
  return (
    <SubscriptionConnectionSection
      title="ChatGPT subscription"
      description={
        connected
          ? "Connected securely on this Unsloth installation."
          : authStatus === "reauthorization_required"
            ? "Your saved authorization is no longer valid. Reconnect to continue."
            : "Authorize in your system browser. Tokens never enter browser storage."
      }
    >
      {flow?.method === "device" && flow.status === "pending" ? (
        <div data-reload-snapshot-sensitive className="space-y-2 text-sm">
          <p>Enter this code in ChatGPT:</p>
          <code className="block w-fit rounded-full bg-muted px-3 py-2 font-mono text-base">{flow.user_code}</code>
          <p className="text-xs text-muted-foreground">Device login may need to be enabled in ChatGPT security or workspace settings.</p>

          <Button
            type="button"
            size="sm"
            variant="outline"
            onClick={() => void copyToClipboard(flow.user_code || "")}
          >
            Copy code
          </Button>

          <p className="text-xs text-muted-foreground">
            Expires {new Date(flow.expires_at * 1000).toLocaleTimeString(undefined, withTimeFormat())}.
          </p>
        </div>
      ) : null}
      {flow?.method === "browser" && flow.status === "pending" ? (
        <div className="space-y-2">
          <p className="text-xs text-muted-foreground">If the browser cannot return automatically, paste the complete localhost callback URL.</p>
          <div className="flex gap-2">
            <Input data-reload-snapshot-sensitive value={callbackUrl} onChange={(event) => setCallbackUrl(event.target.value)} placeholder="http://localhost:1455/auth/callback?..." />
            <Button type="button" variant="outline" disabled={busy || !callbackUrl.trim()} onClick={() => void complete()}>Complete</Button>
          </div>
        </div>
      ) : null}
      {flow?.status === "cancelled" ? (
        <p className="text-xs text-muted-foreground">Authorization cancelled.</p>
      ) : null}

      {connected && activeProviderId ? (
        <CodexUsage key={activeProviderId} providerId={activeProviderId} />
      ) : null}
      {visibleError ? <p role="alert" className="text-xs text-destructive">{visibleError}</p> : null}
      <div className="flex flex-wrap gap-2">
        {!connected ? (
          <>
            <Button variant="dark" type="button" size="sm" disabled={busy} onClick={() => void start("browser")}>
              {authStatus === "reauthorization_required" ? "Reconnect in browser" : "Connect in browser"}
            </Button>
            <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => void start("device")}>Use device code</Button>
            {flow?.status === "pending" ? (
              <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={() => void cancel()}>Cancel</Button>
            ) : null}
          </>
        ) : (
          <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => void disconnect()}>Disconnect locally</Button>
        )}
      </div>
    </SubscriptionConnectionSection>
  );
}

function windowLabel(seconds: number | null, index: number): string {
  if (!seconds) return `Limit ${index + 1}`;
  if (seconds === 604800) return "Weekly";
  if (seconds % 86400 === 0) return `${seconds / 86400}-day`;
  if (seconds % 3600 === 0) return `${seconds / 3600}-hour`;
  return `${Math.ceil(seconds / 60)}-minute`;
}

function CodexUsage({ providerId }: { providerId: string }) {
  const [windows, setWindows] = useState<CodexUsageWindow[] | null>(null);
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    let active = true;
    fetchCodexUsage(providerId)
      .catch(() => [])
      .then((result) => {
        if (active) setWindows(result);
      });
    return () => { active = false; };
  }, [providerId, refresh]);

  return (
    <div className="space-y-3 text-sm">
      <div className="flex items-center justify-between">
        <span className="font-medium">Codex usage</span>
        <Button type="button" size="sm" variant="ghost" disabled={!windows}
          onClick={() => {
            setWindows(null);
            setRefresh((value) => value + 1);
          }}>
          Refresh
        </Button>
      </div>
      {!windows?.length ? (
        <p role="status" className="text-xs text-muted-foreground">
          {windows ? "Usage unavailable for this connection." : "Loading usage…"}
        </p>
      ) : windows.map(({ seconds, used_percent, reset_at }, index) => {
        const label = windowLabel(seconds, index);
        return (
          <div className="space-y-1" key={label}>
            <div className="flex justify-between text-xs">
              <span>{label}</span>
              <span className="tabular-nums">{used_percent}% used</span>
            </div>
            <UsageProgress aria-label={label} value={used_percent} />
            {reset_at && (
              <p className="text-xs text-muted-foreground">
                Resets {new Date(reset_at * 1000).toLocaleString(undefined, withTimeFormat({
                  month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
                }))}
              </p>
            )}
          </div>
        );
      })}
    </div>
  );
}
