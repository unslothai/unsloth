// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { authFetch } from "@/features/auth";
import { useT } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { useCallback, useEffect, useState } from "react";
import { AgentIcon } from "./agent-command-block";
import {
  type ClaudeDesktopStatus,
  desktopAction,
} from "./claude-desktop-switch";

const BASE = "/api/settings/claude-desktop";

export function ClaudeDesktopCard() {
  const t = useT();
  const [status, setStatus] = useState<ClaudeDesktopStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);

  const call = useCallback(async (path: string, quit?: boolean) => {
    const res = await authFetch(
      BASE + path,
      quit === undefined
        ? undefined
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ quit }),
          },
    );
    if (!res.ok) {
      throw new Error(await readFastApiError(res, "Claude Desktop"));
    }
    const next = (await res.json()) as ClaudeDesktopStatus;
    setStatus(next);
    return next;
  }, []);

  useEffect(() => {
    authFetch(BASE)
      .then((res) => (res.ok ? res.json() : null))
      .then(setStatus)
      .catch(() => undefined);
  }, []);

  if (!(status?.installed && status.local)) {
    return null;
  }
  const closed = status.connected && !status.running;
  const label = closed
    ? t("settings.agents.claudeDesktop.open")
    : status.connected
      ? t("settings.agents.claudeDesktop.disconnect")
      : t("onboarding.connect.connect");
  const toggle = async (quit: boolean) => {
    setBusy(true);
    setError(null);
    try {
      const action = desktopAction(status.connected, await call(""), quit);
      if (!action) {
        return;
      }
      if (action === "stale") {
        setError(t("settings.agents.claudeDesktop.stateChanged"));
        return;
      }
      if (action === "confirm") {
        setConfirming(true);
        return;
      }
      await call(action, quit);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };
  const disconnectWhileClosed = async () => {
    setBusy(true);
    setError(null);
    try {
      const fresh = await call("");
      if (fresh.connected && !fresh.running) {
        await call("/disconnect", false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div
      data-testid="claude-desktop-card"
      className="flex min-w-0 items-center gap-3 rounded-2xl border border-border/60 px-3.5 py-3"
    >
      <AgentIcon logo="anthropic" />
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="truncate text-sm font-medium text-foreground">
          Claude Desktop
          {status.connected && status.model ? ` · ${status.model}` : ""}
        </span>
        <span
          className={
            error ? "text-xs text-destructive" : "text-xs text-muted-foreground"
          }
        >
          {error ?? t("settings.agents.claudeDesktop.description")}
        </span>
      </div>
      {closed ? (
        <div className="flex items-center gap-2">
          <Button size="sm" disabled={busy} onClick={() => void toggle(false)}>
            {label}
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={busy}
            onClick={() => void disconnectWhileClosed()}
          >
            {t("settings.agents.claudeDesktop.disconnect")}
          </Button>
        </div>
      ) : (
        <Button
          size="sm"
          variant={status.connected ? "outline" : "default"}
          disabled={busy}
          onClick={() => void toggle(false)}
        >
          {label}
        </Button>
      )}
      <AlertDialog open={confirming} onOpenChange={setConfirming}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {t("settings.agents.claudeDesktop.quitTitle")}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {t("settings.agents.claudeDesktop.quitBody")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction onClick={() => void toggle(true)}>
              {label}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
