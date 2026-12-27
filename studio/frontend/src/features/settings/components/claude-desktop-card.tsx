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
import { cn } from "@/lib/utils";
import { useCallback, useEffect, useState } from "react";
import { AgentIcon } from "./agent-command-block";
import {
  type ClaudeDesktopStatus,
  type DesktopIntent,
  desktopAction,
} from "./claude-desktop-switch";

const BASE = "/api/settings/claude-desktop";

export function ClaudeDesktopCard() {
  const t = useT();
  const [status, setStatus] = useState<ClaudeDesktopStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<DesktopIntent | null>(null);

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
    const refresh = () => {
      authFetch(BASE)
        .then((res) => (res.ok ? res.json() : null))
        .then((next) => next && setStatus(next))
        .catch(() => undefined);
    };
    refresh();
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, []);

  if (!(status?.installed && status.local)) {
    return null;
  }
  const labels: Record<DesktopIntent, string> = {
    connect: t("onboarding.connect.connect"),
    disconnect: t("settings.agents.claudeDesktop.disconnect"),
    open: t("settings.agents.claudeDesktop.open"),
  };
  const intents: DesktopIntent[] = status.connected
    ? status.running
      ? ["disconnect"]
      : ["disconnect", "open"]
    : ["connect"];
  const run = async (intent: DesktopIntent, quit: boolean) => {
    setBusy(true);
    setError(null);
    try {
      const action = desktopAction(intent, await call(""), quit);
      if (!action) {
        return;
      }
      if (action === "changed") {
        setError(t("settings.agents.claudeDesktop.stateChanged"));
        return;
      }
      if (action === "confirm") {
        setConfirming(intent);
        return;
      }
      await call(action, quit);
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
          className={cn(
            "text-xs",
            error
              ? "text-destructive"
              : status.notice
                ? "text-amber-600 dark:text-amber-400"
                : "text-muted-foreground",
          )}
        >
          {error ??
            status.notice ??
            t("settings.agents.claudeDesktop.description")}
        </span>
      </div>
      {intents.map((intent) => (
        <Button
          key={intent}
          size="sm"
          variant={intent === "disconnect" ? "outline" : "default"}
          disabled={busy}
          onClick={() => void run(intent, false)}
        >
          {labels[intent]}
        </Button>
      ))}
      <AlertDialog
        open={confirming !== null}
        onOpenChange={(open) => !open && setConfirming(null)}
      >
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
            <AlertDialogAction
              onClick={() => confirming && void run(confirming, true)}
            >
              {labels[confirming ?? intents[0]]}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
