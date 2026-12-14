// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { ConnectionStatusLine, RemoteToolsPausedNotice } from "@/features/chat";
import type {
  McpServerConfig,
  McpServerToolInfo,
} from "@/features/chat";
import { SettingsSection } from "@/features/settings";
import { openExternalLink } from "@/lib/open-link";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ConnectorAuthState, ConnectorEntry } from "./api";
import { SignInWaiting } from "./connector-connect";
import { FieldRow, SubpageHeader } from "./connector-layout";
import { ConnectorLogo } from "./connector-logo";
import { type ConnectorStatus, serverHost, toolsSummary } from "./connector-model";
import type { SignInState } from "./use-connector-sign-in";

function ToolRow({
  tool,
  enabled,
  disabled,
  onChange,
}: {
  tool: McpServerToolInfo;
  enabled: boolean;
  disabled: boolean;
  onChange: (enabled: boolean) => void;
}) {
  const t = useT();
  const label = tool.title?.trim() || tool.name;
  return (
    <div className="flex items-start justify-between gap-4 py-2.5" data-connector-tool={tool.name}>
      <div className="flex min-w-0 flex-col gap-0.5">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          <span className="truncate text-sm font-medium" title={tool.name}>
            {label}
          </span>
          {label !== tool.name ? (
            <span className="truncate font-mono text-ui-11 text-muted-foreground">{tool.name}</span>
          ) : null}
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
        {tool.description ? (
          <p className="line-clamp-2 text-xs leading-snug text-muted-foreground" title={tool.description}>
            {tool.description}
          </p>
        ) : null}
      </div>
      <Switch
        className="mt-0.5 shrink-0"
        checked={enabled}
        disabled={disabled}
        onCheckedChange={onChange}
        aria-label={label}
      />
    </div>
  );
}

export function ConnectorDetail({
  server,
  entry,
  status,
  authState,
  tools,
  toolsLoading,
  toolsFailed,
  busy,
  checking,
  signIn,
  signInPrompted,
  onBack,
  onEnabledChange,
  onSignIn,
  onSignOut,
  onCheck,
  onEdit,
  onDelete,
  onToolsChange,
  onReopen,
  onCancelSignIn,
}: {
  server: McpServerConfig;
  entry: ConnectorEntry | undefined;
  status: ConnectorStatus;
  authState: ConnectorAuthState | undefined;
  tools: McpServerToolInfo[] | null;
  toolsLoading: boolean;
  toolsFailed: boolean;
  busy: boolean;
  checking: boolean;
  signIn: SignInState | undefined;
  signInPrompted: boolean;
  onBack: () => void;
  onEnabledChange: (enabled: boolean) => void;
  onSignIn: (fresh: boolean) => void;
  onSignOut: () => void;
  onCheck: () => void;
  onEdit: () => void;
  onDelete: () => void;
  onToolsChange: (disabled: string[]) => void;
  onReopen: () => void;
  onCancelSignIn: () => void;
}) {
  const t = useT();
  const disabled = new Set(server.disabled_tools ?? []);
  const signedIn = authState === "signed_in";
  const waiting = signIn && signIn.status !== "failed";
  const allOff = tools !== null && tools.length > 0 && tools.every((tool) => disabled.has(tool.name));
  const headers = Object.keys(server.headers);
  const tokenHeader = entry?.token_header ?? (headers.length === 1 ? headers[0] : undefined);

  return (
    <div className="@container -mt-3 flex shrink-0 flex-col gap-2" data-connector-detail={server.id}>
      <SubpageHeader title={server.display_name} onBack={onBack} />
      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-4 pb-6">
        <div className="flex items-start gap-4 pt-2">
          <span className="flex size-11 shrink-0 items-center justify-center rounded-2xl border border-border/60 bg-background">
            <ConnectorLogo connectorId={entry?.id ?? null} name={server.display_name} className="size-6" />
          </span>
          <div className="flex min-w-0 flex-1 flex-col gap-1">
            <h1 className="truncate text-xl font-semibold font-heading">{server.display_name}</h1>
            <ConnectionStatusLine status={status} className="text-sm" />
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
              <span className="truncate font-mono" title={server.url}>
                {serverHost(server.url)}
              </span>
              {entry?.docs_url ? (
                <button
                  type="button"
                  onClick={() => openExternalLink(entry.docs_url ?? "")}
                  className="inline-flex items-center gap-0.5 rounded-sm text-control-accent underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                >
                  {t("settings.agents.docs")}
                  <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
                </button>
              ) : null}
            </div>
          </div>
        </div>

        {waiting && signIn ? (
          <SignInWaiting
            name={server.display_name}
            state={signIn}
            onReopen={onReopen}
            onCancel={onCancelSignIn}
          />
        ) : signIn?.status === "failed" ? (
          <p role="alert" className="text-xs leading-snug text-destructive" data-connector-error="">
            {signIn.error}
          </p>
        ) : null}

        <section className="flex flex-col">
          <RemoteToolsPausedNotice />
          <FieldRow
            id="connector-enabled"
            label={t("settings.connectors.use")}
            description={t("settings.connectors.scope")}
          >
            <div className="flex justify-end">
              <Switch
                id="connector-enabled"
                checked={server.is_enabled}
                disabled={busy}
                onCheckedChange={onEnabledChange}
                aria-label={t("settings.connectors.use")}
              />
            </div>
          </FieldRow>
          {server.use_oauth ? (
            <FieldRow
              label={t("settings.tabs.profile")}
              description={
                signedIn
                  ? t("settings.connectors.signedIn")
                  : authState === "expired"
                    ? t("settings.connectors.expired")
                    : t("settings.connectors.signedOut")
              }
            >
              <div className="flex flex-wrap justify-end gap-2">
                {signedIn ? (
                  <>
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      disabled={busy || Boolean(waiting)}
                      onClick={() => onSignIn(true)}
                    >
                      {t("settings.connectors.switchAccount")}
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      disabled={busy || Boolean(waiting)}
                      onClick={onSignOut}
                    >
                      {t("settings.connectors.signOut")}
                    </Button>
                  </>
                ) : (
                  <Button
                    type="button"
                    size="sm"
                    variant="primary"
                    disabled={busy || Boolean(waiting)}
                    onClick={() => onSignIn(false)}
                    autoFocus={signInPrompted}
                    className={signInPrompted ? "ring-2 ring-ring ring-offset-2 ring-offset-background" : undefined}
                    data-connector-sign-in-button=""
                  >
                    {authState === "expired" ? t("settings.connectors.expired") : t("settings.connectors.signIn")}
                  </Button>
                )}
              </div>
            </FieldRow>
          ) : tokenHeader && (!entry || entry.auth === "token") ? (
            <FieldRow label={t("settings.connectors.token")} description={tokenHeader}>
              <div className="flex justify-end">
                <Button type="button" size="sm" variant="outline" disabled={busy} onClick={onEdit}>
                  {t("settings.connectors.replace")}
                </Button>
              </div>
            </FieldRow>
          ) : null}
          {headers.length > 1 ? (
            <p className="text-xs text-muted-foreground">{t("settings.connectors.header")} · {t("shell.commandPalette.manageMcpServers")}</p>
          ) : null}
          <FieldRow label={t("settings.voice.dictation.connectionLabel")}>
            <div className="flex justify-end gap-2">
              {entry ? null : (
                <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={onEdit}>
                  {t("settings.apiKeys.audioApi.edit")}
                </Button>
              )}
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={busy || checking || (server.use_oauth && !signedIn)}
                onClick={onCheck}
              >
                {checking ? <Spinner className="size-3.5" data-icon="inline-start" /> : null}
                {t("settings.connectors.check")}
              </Button>
            </div>
          </FieldRow>
        </section>

        <SettingsSection
          title={t("settings.mcp.tools.title")}
          description={
            tools && tools.length > 0
              ? toolsSummary(t, tools.length, tools.filter((tool) => disabled.has(tool.name)).length)
              : undefined
          }
          action={
            tools && tools.length > 1 ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
                disabled={busy}
                onClick={() => onToolsChange(allOff ? [] : tools.map((tool) => tool.name))}
              >
                {allOff ? t("settings.mcp.tools.selectAll") : t("settings.mcp.tools.selectNone")}
              </Button>
            ) : undefined
          }
        >
          {toolsLoading ? (
            <div className="flex items-center gap-2 py-3 text-xs text-muted-foreground">
              <Spinner className="size-3.5" />
              {t("settings.connectors.loading")}
            </div>
          ) : tools === null ? (
            status.action !== "sign-in" && status.action !== "reconnect" && toolsFailed ? (
              <div className="flex items-center justify-between gap-3 py-3" data-connector-tools-error="">
                <p className="text-xs text-muted-foreground">{t("settings.connectors.toolsFailed")}</p>
                <Button type="button" size="sm" variant="outline" disabled={busy || checking} onClick={onCheck}>
                  {checking ? <Spinner className="size-3.5" data-icon="inline-start" /> : null}
                  {t("settings.connectors.check")}
                </Button>
              </div>
            ) : (
              <p className="py-3 text-xs text-muted-foreground">
                {status.action === "sign-in" || status.action === "reconnect"
                  ? t("settings.connectors.signIn")
                  : t("settings.connectors.check")}
              </p>
            )
          ) : tools.length === 0 ? (
            <p className="py-3 text-xs text-muted-foreground">{t("shell.commandPalette.noResults")}</p>
          ) : (
            <div className="flex flex-col divide-y divide-border/50">
              {tools.map((tool) => (
                <ToolRow
                  key={tool.name}
                  tool={tool}
                  enabled={!disabled.has(tool.name)}
                  disabled={busy}
                  onChange={(on) => {
                    const next = new Set(disabled);
                    if (on) next.delete(tool.name);
                    else next.add(tool.name);
                    onToolsChange([...next]);
                  }}
                />
              ))}
            </div>
          )}
        </SettingsSection>

        <div className="flex justify-start border-t border-border/60 pt-4">
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className="text-destructive hover:text-destructive"
            disabled={busy}
            onClick={onDelete}
          >
            {t("settings.connectors.remove")}
          </Button>
        </div>
      </div>
    </div>
  );
}
