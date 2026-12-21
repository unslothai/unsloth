// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable react-refresh/only-export-components */
import { useEffect, useState } from "react";
import { toast } from "sonner";

import { Button, buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { openExternalLink } from "@/lib/open-link";

import {
  type McpOauthSignin,
  type McpServerConfig,
  completeMcpOauthSignin,
  listMcpOauthSignins,
} from "./api/mcp-servers-api";
import { normalizeMcpUrl } from "./mcp-server-url";

export function usePendingMcpSignins(active: boolean): McpOauthSignin[] {
  const [signins, setSignins] = useState<McpOauthSignin[]>([]);
  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    const poll = () =>
      listMcpOauthSignins().then(
        (next) => !cancelled && setSignins(next),
        () => {},
      );
    void poll();
    const timer = window.setInterval(poll, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
      setSignins([]);
    };
  }, [active]);
  return signins;
}

export function mcpSigninName(
  signin: McpOauthSignin,
  servers: McpServerConfig[],
): string {
  const url = normalizeMcpUrl(signin.url);
  return (
    servers.find((server) => normalizeMcpUrl(server.url) === url)
      ?.display_name ?? new URL(signin.url).host
  );
}

function SigninRow({
  signin,
  name,
}: {
  signin: McpOauthSignin;
  name: string;
}) {
  const [callbackUrl, setCallbackUrl] = useState("");
  const [busy, setBusy] = useState(false);

  async function complete() {
    setBusy(true);
    try {
      await completeMcpOauthSignin(callbackUrl.trim());
      setCallbackUrl("");
    } catch (err) {
      toast.error("Sign-in failed", {
        description: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-w-0 flex-col gap-2 rounded-lg border px-3 py-2">
      <div className="flex items-center justify-between gap-3">
        <span className="min-w-0 truncate text-sm">
          Sign in to {name} to finish connecting.
        </span>
        <a
          href={signin.authorization_url}
          target="_blank"
          rel="noopener noreferrer"
          className={buttonVariants({ size: "sm", className: "shrink-0" })}
          onClick={(event) => {
            event.preventDefault();
            openExternalLink(signin.authorization_url);
          }}
        >
          Sign in
        </a>
      </div>
      <p className="text-xs text-muted-foreground">
        If the page after sign-in does not load, paste its address here.
      </p>
      <div className="flex gap-2">
        <Input
          data-reload-snapshot-sensitive
          aria-label="Address after sign-in"
          value={callbackUrl}
          onChange={(event) => setCallbackUrl(event.target.value)}
          placeholder="http://127.0.0.1:…/callback?code=…"
        />
        <Button
          type="button"
          variant="outline"
          disabled={busy || !callbackUrl.trim()}
          onClick={() => void complete()}
        >
          Complete
        </Button>
      </div>
    </div>
  );
}

export function McpOauthSignins({
  active,
  servers,
}: {
  active: boolean;
  servers: McpServerConfig[];
}) {
  const signins = usePendingMcpSignins(active);
  if (signins.length === 0) return null;
  return (
    <div className="flex min-w-0 flex-col gap-2">
      {signins.map((signin) => (
        <SigninRow
          key={signin.authorization_url}
          signin={signin}
          name={mcpSigninName(signin, servers)}
        />
      ))}
    </div>
  );
}
