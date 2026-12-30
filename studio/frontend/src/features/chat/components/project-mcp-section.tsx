// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { openAppsPage } from "@/features/connectors";
import { ConnectorLogo, UNSLOTH_APP_ID, serverLogoId } from "@/features/connectors/connector-layout";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";
import { subscribeToMcpServerMutationSettlements } from "../api/mcp-server-mutation-tracker";
import { type McpServerConfig, listMcpServers } from "../api/mcp-servers-api";
import { EditorLogo } from "../editor-preview/editor-logo";
import { UNSLOTH_STUDIO_TOOLS_MCP_URL, normalizeMcpUrl } from "../mcp-server-url";
import { withProjectServer } from "../utils/project-servers";
import { ProjectSettingsCard, ProjectSettingsEmpty, ProjectSettingsRow, ProjectSettingsSection } from "./project-settings-card";

const STUDIO_URL = normalizeMcpUrl(UNSLOTH_STUDIO_TOOLS_MCP_URL);

function ServerLogo({ server }: { server: McpServerConfig }) {
  if (server.builtin_id) return <EditorLogo editor={server.builtin_id} className="size-5 shrink-0" />;
  const id = normalizeMcpUrl(server.url) === STUDIO_URL ? UNSLOTH_APP_ID : serverLogoId(server.url, server.connector_id);
  return <ConnectorLogo connectorId={id} name={server.display_name} serverId={server.id} />;
}

export function ProjectMcpSection({ value, onChange }: {
  /** Null: no apps of its own, so its chats start like any other chat. */
  value: string[] | null;
  onChange: (value: string[] | null) => void;
}) {
  const t = useT();
  const [servers, setServers] = useState<McpServerConfig[] | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let cancelled = false;
    const load = () =>
      void listMcpServers().then(
        (rows) => {
          if (cancelled) return;
          setServers(rows.filter((server) => server.is_enabled));
          setFailed(false);
        },
        () => !cancelled && setFailed(true),
      );
    load();
    const unsubscribe = subscribeToMcpServerMutationSettlements(load);
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, []);

  const on = (servers ?? []).map((server) => server.id);
  return (
    <ProjectSettingsSection
      title={t("projectDialog.settings.apps")}
      hint={t("projectDialog.settings.appsHint")}
      action={on.length > 0 ? { label: t("browser.manage"), run: () => openAppsPage({ tab: "apps" }) } : undefined}
    >
      <ProjectSettingsCard>
        {servers?.length ? [
          <ProjectSettingsRow
            key="own"
            label={t("projectDialog.settings.appsOwn")}
            detail={t("projectDialog.settings.appsOwnHint")}
          >
            <Switch
              checked={value !== null}
              onCheckedChange={(own) => onChange(own ? on : null)}
              aria-label={t("projectDialog.settings.appsOwn")}
              data-project-own-apps=""
            />
          </ProjectSettingsRow>,
          ...servers.map((server) => {
            const name = server.display_name || server.id;
            return (
              <ProjectSettingsRow key={server.id} icon={<ServerLogo server={server} />} label={name}>
                <Switch
                  checked={value === null || value.includes(server.id)}
                  onCheckedChange={(use) => onChange(withProjectServer(value, on, server.id, use))}
                  aria-label={name}
                  data-project-server={server.id}
                />
              </ProjectSettingsRow>
            );
          }),
        ] : failed ? (
          <ProjectSettingsEmpty text={t("projectDialog.edit.mcpLoadFailed")} />
        ) : servers ? (
          <ProjectSettingsEmpty
            text={t("projectDialog.settings.appsNone")}
            action={{ label: t("settings.connectors.add"), run: () => openAppsPage({ add: true, tab: "apps" }) }}
          />
        ) : (
          <div className="flex justify-center p-4"><Spinner className="size-4" /></div>
        )}
      </ProjectSettingsCard>
    </ProjectSettingsSection>
  );
}
