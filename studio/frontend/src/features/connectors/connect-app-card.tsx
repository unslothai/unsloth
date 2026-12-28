// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { broadcastMcpServerChange, listMcpServers } from "@/features/chat";
import { type McpPasteServer, parseMcpPaste } from "@/features/chat/api/mcp-servers-api";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useT } from "@/i18n";
import { CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useState } from "react";
import { openAppsPage } from ".";
import { DraftCard } from "./draft-card";
import { ConnectorLogo } from "./connector-layout";

function Connected({ name }: { name: string }) {
  const t = useT();
  return (
    <p className="flex items-center gap-2 text-sm" data-connect-app-done="">
      <HugeiconsIcon icon={CheckmarkCircle02Icon} className="size-4 text-primary" />
      {name} · {t("settings.connectors.connected")}
    </p>
  );
}

export default function ConnectAppCard({ name, reason, config, entryId }: {
  name: string;
  reason: string;
  config: string;
  entryId: string | null;
}) {
  const t = useT();
  const [drafts, setDrafts] = useState<McpPasteServer[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [added, setAdded] = useState<string[]>([]);
  const [dismissed, setDismissed] = useState(false);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let stopped = false;
    const failed = (cause: unknown) => !stopped && setError(cause instanceof Error ? cause.message : String(cause));
    if (config) {
      parseMcpPaste(config, true).then(({ servers }) => {
        if (stopped) return;
        setAdded(servers.filter((server) => server.exists).map((server) => server.name));
        setDrafts(servers.filter((server) => !server.exists));
      }, failed);
      return () => { stopped = true; };
    }
    const check = () => void listMcpServers().then(
      (servers) => !stopped && setConnected(servers.some((server) => server.connector_id === entryId)), failed,
    );
    check();
    window.addEventListener("focus", check);
    return () => {
      stopped = true;
      window.removeEventListener("focus", check);
    };
  }, [config, entryId]);

  let body: ReactNode;
  if (error) body = <p role="alert" className="text-sm text-destructive">{error}</p>;
  else if (!config) {
    body = connected ? <Connected name={name} /> : (
      <div className="flex items-center gap-3">
        <ConnectorLogo connectorId={entryId} name={name} />
        <span className="min-w-0 flex-1 truncate text-sm font-medium">{name}</span>
        <Button type="button" size="sm" variant="primary" onClick={() => openAppsPage({ tab: "apps", entryId, chatEpoch: useChatRuntimeStore.getState().mcpChatEpoch })}>
          {t("settings.connectors.connect")}
        </Button>
      </div>
    );
  } else if (!drafts) body = <Spinner className="size-4" />;
  else {
    body = (
      <>
        {added.map((done) => <Connected key={done} name={done} />)}
        {!dismissed && drafts.map((draft) => (
          <DraftCard
            key={`${draft.name}:${draft.url}`}
            draft={draft}
            suggested={true}
            onFill={async (values) => {
              const { servers } = await parseMcpPaste(config, true, values);
              return servers.find((server) => server.name === draft.name) ?? draft;
            }}
            onAdded={({ server }) => {
              setAdded((current) => [...current, server.display_name]);
              setDrafts((current) => (current ?? []).filter((other) => other !== draft));
              if (server.is_enabled) useChatRuntimeStore.getState().includeMcpServer(server.id);
              broadcastMcpServerChange();
            }}
            onSignIn={(ready) => openAppsPage({ draft: ready, chatEpoch: useChatRuntimeStore.getState().mcpChatEpoch })}
            onDismiss={() => setDismissed(true)}
          />
        ))}
      </>
    );
  }
  if (dismissed && added.length === 0) return null;
  return (
    <div className="my-2 flex w-full max-w-xl flex-col gap-3 rounded-xl border bg-card p-3 text-card-foreground shadow-xs" data-slot="connect-app">
      <div className="flex flex-col gap-1">
        <p className="text-xs text-muted-foreground">{t("settings.connectors.suggested")}</p>
        {reason && <p className="text-sm">{reason}</p>}
      </div>
      {body}
    </div>
  );
}
