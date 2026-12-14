// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { authFetch } from "@/features/auth";
import { useT } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { useCallback, useEffect, useState } from "react";
import { AgentIcon } from "./agent-command-block";

type Status = {
  installed: boolean;
  connected: boolean;
  model: string | null;
  local: boolean;
};

const BASE = "/api/settings/claude-desktop";

export function ClaudeDesktopCard() {
  const t = useT();
  const [status, setStatus] = useState<Status | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const call = useCallback(async (path: string, method: string) => {
    const res = await authFetch(BASE + path, { method });
    if (!res.ok) {
      throw new Error(await readFastApiError(res, "Claude Desktop"));
    }
    setStatus((await res.json()) as Status);
  }, []);

  useEffect(() => {
    // An older backend, a remote browser or a non-owner has no card.
    authFetch(BASE)
      .then((res) => (res.ok ? res.json() : null))
      .then(setStatus)
      .catch(() => undefined);
  }, []);

  if (!status?.installed || !status.local) {
    return null;
  }
  const toggle = async () => {
    setBusy(true);
    setError(null);
    try {
      await call(status.connected ? "/disconnect" : "/connect", "POST");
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
            error
              ? "text-xs text-destructive"
              : "text-xs text-muted-foreground"
          }
        >
          {error ?? t("settings.agents.claudeDesktop.description")}
        </span>
      </div>
      <Button
        size="sm"
        variant={status.connected ? "outline" : "default"}
        disabled={busy}
        onClick={() => void toggle()}
      >
        {status.connected
          ? t("settings.agents.claudeDesktop.disconnect")
          : t("onboarding.connect.connect")}
      </Button>
    </div>
  );
}
