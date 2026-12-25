// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { ArrowUpRight01Icon, Refresh01Icon, ViewIcon, ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { openExternalLink } from "@/lib/open-link";
import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { McpPermission } from "../chat/api/mcp-servers-api";
import { ConnectionStatusLine, RemoteToolsPausedNotice } from "@/features/chat";
import type { McpServerConfig, McpServerToolInfo } from "@/features/chat";
import { useState } from "react";
import type { ConnectorAuthState, ConnectorEntry } from "./api";
import { SignInWaiting } from "./connector-connect";
import {
  ConnectorAddress, ConnectorError, ConnectorLogo, ConnectorSearch, FieldRow, SubpageHeader, serverLogoId,
} from "./connector-layout";
import { type ConnectorProbe, type ConnectorStatus, type ToolChoice, discordInstallUrl, filterTools, isLocalServer, maskAccount, serverLabel, toolChoice, toolsSummary } from "./connector-model";
import type { SignInState } from "./use-connector-sign-in";

function ToolRow({ tool, choice, disabled, onChange }: {
  tool: McpServerToolInfo;
  choice: ToolChoice;
  disabled: boolean;
  onChange: (choice: ToolChoice) => void;
}) {
  const t = useT();
  const [expanded, setExpanded] = useState(false);
  const label = tool.title?.trim() || tool.name;
  const description = tool.description?.trim();
  const long = description && description.length > 140;
  return (
    <div className="flex items-start justify-between gap-4 py-3" data-connector-tool={tool.name}>
      <div className="flex min-w-0 flex-col gap-0.5">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          <span className="min-w-0 text-sm font-medium [overflow-wrap:anywhere]" title={tool.name}>
            {label}
          </span>
          {label !== tool.name && (
            <span className="min-w-0 [overflow-wrap:anywhere] font-mono text-ui-11 text-muted-foreground">
              {tool.name}
            </span>
          )}
          {tool.destructive ? (
            <span className="shrink-0 rounded-full border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-ui-10 leading-none text-amber-700 dark:text-amber-400">
              {t("settings.connectors.destructive")}
            </span>
          ) : tool.readOnly ? (
            <span className="shrink-0 rounded-full border border-border/70 px-1.5 py-0.5 text-ui-10 leading-none text-muted-foreground">
              {t("settings.connectors.readOnly")}
            </span>
          ) : null}
        </div>
        {description && (
          <p className="whitespace-pre-line text-xs leading-relaxed text-muted-foreground [overflow-wrap:anywhere]">
            {long && !expanded
              ? `${description.slice(0, 136).replace(/\s+\S*$/u, "").replace(/[.,;:]+$/, "")}…`
              : description}
            {long && (
              <button
                type="button"
                aria-expanded={expanded}
                onClick={() => setExpanded(!expanded)}
                className="ms-1 rounded-sm font-medium text-foreground underline-offset-2 hover:underline focus-visible:outline-ring"
              >
                {expanded ? t("shell.navigation.showLess") : t("shell.navigation.showMore")}
              </button>
            )}
          </p>
        )}
      </div>
      <Select value={choice} disabled={disabled} onValueChange={(value) => onChange(value as ToolChoice)}>
        <SelectTrigger size="sm" className={choice === "off" ? "h-8 w-auto shrink-0 text-xs text-muted-foreground" : "h-8 w-auto shrink-0 text-xs"} aria-label={label}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end">
          <SelectItem value="allow">{t("settings.connectors.toolAllow")}</SelectItem>
          <SelectItem value="ask">{t("settings.connectors.toolAsk")}</SelectItem>
          <SelectItem value="off">{t("settings.mcp.status.off")}</SelectItem>
        </SelectContent>
      </Select>
    </div>
  );
}

export function ConnectorDetail({
  server, entry, discordApp, telegramWebhook, status, authState, account, tools, toolsLoading, busy, checking, signIn,
  onBack, fromGoogle, onEnabledChange, onSignIn, onSignOut, onCheck, onEdit,
  onDelete, onClearData, onAddAccount, onToolsChange, onReopen, onCancelSignIn, onAllSettings, onPermissionChange, onShareChange, onToolChoice,
}: {
  server: McpServerConfig;
  entry: ConnectorEntry | undefined;
  discordApp?: ConnectorProbe["discordApp"];
  telegramWebhook?: boolean;
  status: ConnectorStatus;
  authState: ConnectorAuthState | undefined;
  account?: string;
  tools: McpServerToolInfo[] | null | undefined;
  toolsLoading: boolean;
  busy: boolean;
  checking: boolean;
  signIn: SignInState | undefined;
  onBack: () => void;
  fromGoogle?: boolean;
  onEnabledChange: (enabled: boolean) => void;
  onSignIn: (fresh: boolean) => void;
  onSignOut: () => void;
  onCheck: () => void;
  onEdit: () => void;
  onDelete: () => void;
  onClearData: () => void;
  onAddAccount?: () => void;
  onToolsChange: (tools: McpServerToolInfo[], enabled: boolean) => void;
  onReopen: () => void;
  onCancelSignIn: () => void;
  onAllSettings: () => void;
  onPermissionChange: (tool: string, choice: McpPermission) => void;
  onShareChange: (shared: boolean) => void;
  onToolChoice: (tool: McpServerToolInfo, choice: ToolChoice) => void;
}) {
  const t = useT();
  const local = isLocalServer(server);
  const disabled = new Set(server.disabled_tools ?? []);
  const signedIn = authState === "signed_in";
  const waiting = signIn && signIn.status !== "failed";
  const accountBusy = busy || Boolean(waiting);
  const [query, setQuery] = useState("");
  const [accountShown, setAccountShown] = useState(false);
  const searchable = Boolean(tools && tools.length > 5);
  const filter = searchable ? query.trim() : "";
  const visible = filterTools(tools ?? [], filter);
  const canCheck = !server.use_oauth || signedIn;
  const allOff = visible.every((tool) => disabled.has(tool.name));
  const headers = Object.keys(server.headers);
  const tokenHeader = entry?.token_header ?? (headers.length === 1 ? headers[0] : undefined);
  const installUrl = entry?.id === "discord" && discordApp && discordInstallUrl(discordApp.application_id);
  const tokenRow = !local && headers.length < 2 && Boolean(tokenHeader) && (!entry || entry.auth === "token");
  return (
    <div className="@container -mt-3 flex shrink-0 flex-col gap-5" data-connector-detail={server.id}>
      <SubpageHeader parent={fromGoogle ? "Google Workspace" : undefined} onBack={onBack} />
      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-5 pb-6">
        <div className="flex flex-wrap items-center gap-3.5">
          <span className="flex size-12 shrink-0 items-center justify-center rounded-[10px] border border-border/60 bg-muted/40 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
            <ConnectorLogo connectorId={serverLogoId(server.url, entry?.id)} name={server.display_name} serverId={server.id} className="size-6" />
          </span>
          <div className="flex min-w-0 flex-1 basis-44 flex-col gap-1">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <h1 className="text-xl font-semibold font-heading [overflow-wrap:anywhere]">
                {server.display_name}
              </h1>
              <ConnectionStatusLine status={{ ...status, detail: undefined }} />
            </div>
            {local ? (
              <span className="text-xs text-muted-foreground [overflow-wrap:anywhere]">
                {t("settings.connectors.runsHere", { program: serverLabel(server) })}
              </span>
            ) : <ConnectorAddress url={server.url} docs={entry?.docs_url} />}
          </div>
          <div className="flex flex-wrap gap-2">
            {(!entry || entry.id === "slack" ||
              (entry.id === "dropbox" && (entry.needs_client || server.oauth_client_id))) && (
              <Button type="button" size="sm" variant="ghost" disabled={accountBusy} onClick={onEdit}>
                {entry?.id === "slack" ? t("settings.connectors.slackAccess") : t("settings.apiKeys.audioApi.edit")}
              </Button>
            )}
            <label className="flex items-center gap-2 text-sm text-muted-foreground">
              {t("settings.connectors.use")}
              <Switch checked={server.is_enabled} disabled={accountBusy} onCheckedChange={onEnabledChange} />
            </label>
            {canCheck && (
              <Button type="button" size="sm" variant="outline" disabled={busy || checking} onClick={onCheck}>
                {checking ? <Spinner className="size-3.5" /> : <HugeiconsIcon icon={Refresh01Icon} className="size-3.5" />}
                {t("settings.connectors.check")}
              </Button>
            )}
          </div>
        </div>

        {waiting && signIn ? (
          <SignInWaiting name={server.display_name} state={signIn} onReopen={onReopen} onCancel={onCancelSignIn} />
        ) : signIn?.status === "failed" ? (
          <ConnectorError>{signIn.error}</ConnectorError>
        ) : null}

        {status.tone === "error" && status.full && <ConnectorError>{status.full}</ConnectorError>}
        {telegramWebhook && (
          <p role="status" className="text-sm text-muted-foreground">
            This bot delivers messages to a webhook. Only sending is available here.
            To read messages, use a bot without a webhook and check the connection again.
          </p>
        )}
        {installUrl && discordApp && (
          <div className="flex flex-wrap items-center gap-2">
            <Button type="button" size="sm" onClick={() => openExternalLink(installUrl)}>
              {t("settings.connectors.discordInstall")} <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-4" />
            </Button>
            {!discordApp.message_content && (
              <Button
                type="button" size="sm" variant="outline"
                onClick={() => openExternalLink("https://discord.com/developers/applications/" + discordApp.application_id + "/bot")}
              >
                Message Content Intent <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-4" />
              </Button>
            )}
          </div>
        )}
        <RemoteToolsPausedNotice />
        {(server.use_oauth || tokenRow) && (
          <section className="flex flex-col divide-y divide-border/60 rounded-xl border border-border/80 px-4 py-0.5 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
            {server.use_oauth ? (
              <FieldRow
                label={t("settings.tabs.profile")}
                description={
                  !authState ? t("settings.resources.environment.unknown") : signedIn
                    ? account ? (
                      <>
                        {t("settings.connectors.signedIn")} ·{" "}
                        <button
                          type="button"
                          data-connector-account={accountShown ? "shown" : "hidden"}
                          aria-pressed={accountShown}
                          title={t(accountShown ? "settings.connectors.hideAccount" : "settings.connectors.showAccount")}
                          aria-label={t(accountShown ? "settings.connectors.hideAccount" : "settings.connectors.showAccount")}
                          onClick={() => setAccountShown(!accountShown)}
                          className="inline-flex items-center gap-1 rounded-sm align-bottom text-foreground hover:underline focus-visible:outline-ring"
                        >
                          <span dir="ltr">{accountShown ? account : maskAccount(account)}</span>
                          <HugeiconsIcon icon={accountShown ? ViewOffSlashIcon : ViewIcon} className="size-3" />
                        </button>
                      </>
                    ) : t("settings.connectors.signedIn")
                    : authState === "expired"
                      ? t("settings.connectors.expired")
                      : t("settings.connectors.signedOut")
                }
              >
                <div className="flex flex-wrap justify-end gap-2 @max-[480px]:justify-start">
                  {!authState ? (
                    <Button type="button" size="sm" variant="outline" onClick={onCheck}>
                      {t("desktopStartup.retry")}
                    </Button>
                  ) : signedIn ? (
                    <>
                      <Button type="button" size="sm" variant="ghost" disabled={accountBusy} onClick={() => onSignIn(true)}>
                        {t("settings.connectors.switchAccount")}
                      </Button>
                      <Button type="button" size="sm" variant="outline" disabled={accountBusy} onClick={onSignOut}>
                        {t("settings.connectors.signOut")}
                      </Button>
                    </>
                  ) : (
                    <Button
                      type="button"
                      size="sm"
                      variant="primary"
                      disabled={accountBusy}
                      onClick={() => onSignIn(authState === "expired")}
                      data-connector-sign-in-button=""
                    >
                      {authState === "expired" ? t("settings.connectors.expired") : t("settings.connectors.signIn")}
                    </Button>
                  )}
                </div>
              </FieldRow>
            ) : tokenRow ? (
              <FieldRow label={t("settings.connectors.token")} description={tokenHeader}>
                <div className="flex justify-end @max-[480px]:justify-start">
                  <Button type="button" size="sm" variant="outline" disabled={busy} onClick={onEdit}>
                    {t("settings.connectors.replace")}
                  </Button>
                </div>
              </FieldRow>
            ) : null}
          </section>
        )}

        <section className="rounded-xl border border-border/80 px-4 py-0.5 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
          <FieldRow id="app-permission" label={t("settings.connectors.permission")} description={t("settings.connectors.permissionHint", { mode: t("shell.commandPalette.permissionAuto") })}>
            <Select
              value={server.tool_permissions?.["*"] ?? "changes"}
              disabled={busy}
              onValueChange={(value) => onPermissionChange("*", value as McpPermission)}
            >
              <SelectTrigger id="app-permission" className="h-9 w-auto text-sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent align="end">
                <SelectItem value="changes">{t("settings.connectors.askChanges")}</SelectItem>
                <SelectItem value="ask">{t("settings.connectors.askAlways")}</SelectItem>
                <SelectItem value="allow">{t("settings.connectors.allowAlways")}</SelectItem>
              </SelectContent>
            </Select>
          </FieldRow>
          {!isLocalServer(server) && (
            <FieldRow id="app-share" label={t("settings.connectors.shareAgents")} description={t("settings.connectors.shareAgentsHint")}>
              <Switch
                id="app-share"
                checked={server.is_enabled && Boolean(server.shared_with_agents)}
                disabled={busy || !server.is_enabled}
                onCheckedChange={onShareChange}
              />
            </FieldRow>
          )}
        </section>

        {canCheck && (
          <section className="flex min-w-0 flex-col gap-3" data-settings-label={t("settings.mcp.tools.title")}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2.5">
                <h2 className="settings-heading font-heading text-base font-semibold">{t("settings.mcp.tools.title")}</h2>
                {tools && tools.length > 0 && (
                  <span className="rounded-full bg-muted px-2 py-0.5 text-xs tabular-nums text-muted-foreground">
                    {toolsSummary(t, tools.length, tools.filter((tool) => disabled.has(tool.name)).length)}
                  </span>
                )}
              </div>
              {visible.length > 1 && (
                <Button
                  type="button" variant="ghost" size="sm"
                  className="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
                  disabled={busy || toolsLoading || checking}
                  onClick={() => onToolsChange(visible, allOff)}
                >
                  {allOff ? t("settings.mcp.tools.selectAll") : t("settings.mcp.tools.selectNone")}
                  {filter && ` (${visible.length})`}
                </Button>
              )}
            </div>
            {searchable && (
              <ConnectorSearch value={query} onChange={setQuery} label={t("settings.connectors.searchTools")} />
            )}
            {!tools && (toolsLoading || checking) ? (
              <div role="status" className="flex items-center gap-2 py-3 text-sm text-muted-foreground">
                <Spinner className="size-4" />
                {t("common.loading")}
              </div>
            ) : !tools ? (
              <p className="text-sm leading-relaxed text-muted-foreground [overflow-wrap:anywhere]">
                {tools === null ? t("settings.connectors.toolsFailed") : t("settings.connectors.check")}
              </p>
            ) : visible.length === 0 ? (
              <p role="status" className="py-4 text-center text-sm text-muted-foreground">
                {t("shell.commandPalette.noResults")}
              </p>
            ) : (
              <div className="flex flex-col divide-y divide-border/60" aria-busy={toolsLoading}>
                {visible.map((tool) => (
                  <ToolRow
                    key={tool.name}
                    tool={tool}
                    choice={toolChoice(server, tool)}
                    disabled={busy || toolsLoading || checking}
                    onChange={(choice) => onToolChoice(tool, choice)}
                  />
                ))}
              </div>
            )}
          </section>
        )}

        <div className="flex justify-between border-t border-border/60 pt-4">
          <Button type="button" size="sm" variant="ghost" className="text-destructive hover:text-destructive" disabled={busy} onClick={onDelete}>
            <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
            {t("settings.connectors.remove")}
          </Button>
          <div className="flex flex-wrap justify-end gap-1">
            {onAddAccount && (
              <Button type="button" size="sm" variant="ghost" className="text-muted-foreground" disabled={accountBusy} onClick={onAddAccount} data-connector-add-account="">
                {t("settings.connectors.addAccount")}
              </Button>
            )}
            <Button type="button" size="sm" variant="ghost" className="text-muted-foreground" disabled={accountBusy} onClick={onClearData}>
              {t("settings.connectors.clearData")}
            </Button>
            {!local && (
              <Button type="button" size="sm" variant="ghost" className="text-muted-foreground" disabled={accountBusy} onClick={onAllSettings}>
                {t("settings.connectors.allSettings")}
              </Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
