// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { useT } from "@/i18n";
import { FlowActions, FlowHead, focusesFields, useInFlow } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import type { SlackPermission } from "../chat/api/mcp-servers-api";
import { SlackSetup } from "./slack-setup";
import type { McpServerConfig } from "@/features/chat";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { openExternalLink } from "@/lib/open-link";
import { cn } from "@/lib/utils";
import { ArrowUpRight01Icon, ViewIcon, ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useId, useLayoutEffect, useState } from "react";
import { toast } from "sonner";
import { submitDropboxCode, type ConnectorAuth, type ConnectorEntry } from "./api";
import { CustomIconPicker } from "@/components/custom-icon-picker";
import {
  type ProviderIconShape,
  appIconKey,
  useProviderIcon,
  useProviderIconShape,
} from "@/features/chat/stores/provider-icons-store";
import { ConnectorAddress, ConnectorError, ConnectorLogo, CopyField, FieldRow, SetupStep, SubpageHeader } from "./connector-layout";
import {
  canParseUrl, completeConnectorUrl, connectorClientReady, parseSlackCredentials, slackAppSetup, slackPermissionsChanged,
} from "./connector-model";
import { connectorCallbackUrl, type SignInState } from "./use-connector-sign-in";

export interface ConnectValues {
  name: string;
  url: string;
  auth: ConnectorAuth;
  tokenHeader: string;
  token: string;
  headers?: Record<string, string>;
  clientId: string;
  clientSecret: string;
  slackPermissions?: SlackPermission[];
  isEnabled?: boolean;
  disabledTools?: string[];
  allowedTools?: string[] | null;
  oauthScopes?: string[] | null;
  oauthResource?: string | null;
  /** undefined = unchanged, null = default. */
  icon?: string | null;
  iconShape?: ProviderIconShape;
}

export function SecretInput({ id, value, placeholder, token, onChange }: {
  id: string;
  value: string;
  placeholder?: string;
  token?: boolean;
  onChange: (value: string) => void;
}) {
  const t = useT();
  const [shown, setShown] = useState(false);
  const label = token
    ? shown ? t("settings.general.hideToken") : t("settings.general.showToken")
    : shown ? t("settings.connectors.hideSecret") : t("settings.connectors.showSecret");
  return (
    <div className="relative">
      <Input
        id={id}
        type={shown ? "text" : "password"}
        autoComplete="off"
        spellCheck={false}
        value={value}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        className="h-10 pe-10 text-sm"
      />
      <button
        type="button"
        onClick={() => setShown((open) => !open)}
        className="absolute top-1/2 end-1.5 flex size-7 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        aria-label={label}
      >
        <HugeiconsIcon icon={shown ? ViewOffSlashIcon : ViewIcon} className="size-3.5" />
      </button>
    </div>
  );
}

function DropboxCode({ flowId, onReopen, onCancel }: {
  flowId: string;
  onReopen: () => void;
  onCancel: () => void;
}) {
  const t = useT();
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit() {
    if (busy || !code.trim()) return;
    setBusy(true);
    setError("");
    try {
      await submitDropboxCode(flowId, code.trim());
      setCode("");
    } catch (reason) {
      setBusy(false);
      setError(reason instanceof Error ? reason.message : t("settings.connectors.failed"));
    }
  }
  return (
    <div className="flex flex-col gap-3 rounded-xl border border-border/70 p-4 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
      <FieldRow stacked id="dropbox-code" label={t("settings.connectors.dropboxCode")}>
        <Input
          id="dropbox-code" type="password" autoComplete="off" disabled={busy}
          value={code} onChange={(event) => setCode(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              void submit();
            }
          }}
        />
      </FieldRow>
      {error && <ConnectorError>{error}</ConnectorError>}
      <div className="flex flex-wrap items-center gap-2">
        <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={onReopen}>
          {t("shell.search.footer.open")} Dropbox
          <HugeiconsIcon icon={ArrowUpRight01Icon} data-icon="inline-end" />
        </Button>
        <Button type="button" size="sm" variant="outline" className="ms-auto" onClick={onCancel}>
          {t("common.cancel")}
        </Button>
        <Button type="button" size="sm" disabled={busy || !code.trim()} onClick={() => void submit()}>
          {busy && <Spinner className="size-3.5" />}
          {t("settings.connectors.connect")}
        </Button>
      </div>
    </div>
  );
}

export function SignInWaiting({ name, state, onReopen, onCancel }: {
  name: string;
  state: SignInState;
  onReopen: () => void;
  onCancel: () => void;
}) {
  const t = useT();
  if (state.status === "waiting" && state.dropboxCodeRequired && state.flowId) {
    return <DropboxCode key={state.flowId} flowId={state.flowId} onCancel={onCancel} onReopen={onReopen} />;
  }
  const finishing = state.status === "finishing";
  const link = state.status === "waiting" ? state.authorizationUrl : null;
  return (
    <div
      role="status"
      data-connector-sign-in={state.status}
      className="flex flex-col gap-3 rounded-xl border border-border/60 bg-muted/30 p-4 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]"
    >
      <div className="flex items-start gap-3">
        <Spinner className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
        <div className="flex min-w-0 flex-col gap-0.5">
          <span className="text-sm font-medium">
            {name} · {state.popupBlocked ? t("settings.connectors.blocked") : t("settings.connectors.signingIn")}
          </span>
          {state.status === "waiting" && (
            <span className="text-xs leading-snug text-muted-foreground">{t("settings.connectors.finish")}</span>
          )}
        </div>
      </div>
      <div className="flex flex-wrap justify-end gap-2">
        {link && (
          <Button
            type="button" size="sm" variant="ghost" data-connector-copy-link=""
            onClick={() => {
              void copyToClipboard(link).then((ok) =>
                ok ? toast.success(t("linkMenu.linkCopied")) : toast.error(t("linkMenu.copyFailed")),
              );
            }}
          >
            {t("linkMenu.copyLink")}
          </Button>
        )}
        {link && (
          <Button
            type="button" size="sm" variant={state.popupBlocked ? "primary" : "ghost"}
            onClick={state.openInTab ? () => openExternalLink(link) : onReopen}
          >
            <HugeiconsIcon icon={ArrowUpRight01Icon} data-icon="inline-start" />
            {state.openInTab ? t("browser.suggestedMenu.openInNewTab") : t("settings.connectors.signIn")}
          </Button>
        )}
        <Button type="button" size="sm" variant="outline" onClick={onCancel} disabled={finishing}>
          {t("common.cancel")}
        </Button>
      </div>
    </div>
  );
}

export function ConnectorConnect({ entry, editing, draft, another, kindSwitch, footerStart, onTyped, signIn, busy, error, onBack, onConnect, onReopen, onCancelSignIn }: {
  entry: ConnectorEntry | null;
  editing: McpServerConfig | null;
  draft?: { name: string; url: string; clientId: string } | null;
  another?: { name: string; from: McpServerConfig } | null;
  kindSwitch?: (name: string, more: boolean) => ReactNode;
  footerStart?: ReactNode;
  onTyped?: (typed: boolean) => void;
  signIn: SignInState | undefined;
  busy: boolean;
  error: string | null;
  onBack: () => void;
  onConnect: (values: ConnectValues) => void;
  onReopen: () => void;
  onCancelSignIn: () => void;
}) {
  const t = useT();
  const popup = useInFlow();
  const formId = useId();
  const editingHeader = Object.entries(editing?.headers ?? {}).find(
    ([key]) => !entry || key.toLowerCase() === entry.token_header?.toLowerCase(),
  );
  const [values, setValues] = useState<ConnectValues>(() => ({
    name: editing?.display_name ?? another?.name ?? entry?.name ?? draft?.name ?? "",
    url: editing?.url ?? entry?.url ?? draft?.url ?? "",
    auth: editing ? (editing.use_oauth ? "oauth" : editingHeader ? "token" : "none") : (entry?.auth ?? "oauth"),
    tokenHeader: editingHeader?.[0] ?? entry?.token_header ?? "Authorization",
    token: "",
    clientId: editing?.oauth_client_id ?? another?.from.oauth_client_id ?? draft?.clientId ?? "",
    clientSecret: "",
    slackPermissions: entry?.slack_scopes ? (editing ?? another?.from)?.slack_permissions ?? [] : undefined,
  }));
  const iconKey = editing ? appIconKey(editing.id) : null;
  const storedIcon = useProviderIcon(iconKey);
  const storedShape = useProviderIconShape(iconKey);
  const [iconDraft, setIconDraft] = useState<string | null | undefined>(undefined);
  const [shapeDraft, setShapeDraft] = useState<ProviderIconShape | undefined>(undefined);
  const shownIcon = iconDraft === undefined ? (storedIcon ?? null) : iconDraft;
  const [slackAppOpened, setSlackAppOpened] = useState(false);
  const [urlTouched, setUrlTouched] = useState(false);
  const [advancedToggled, setShowAdvanced] = useState(Boolean(editing?.oauth_client_id));
  const set = (patch: Partial<ConnectValues>) => setValues((current) => ({ ...current, ...patch }));
  // Open when the provider asked for the user's own OAuth app, and never hide a client that was typed in.
  const showAdvanced = advancedToggled || Boolean(signIn?.needsClient) || Boolean(values.clientId.trim());
  const custom = entry === null;
  const given = draft?.url ? draft : { name: "", url: "", clientId: "" };
  const more = values.url.trim() !== given.url || values.clientId !== given.clientId || values.token !== "" || values.clientSecret !== "";
  const typed = more || values.name.trim() !== given.name;
  useLayoutEffect(() => {
    onTyped?.(typed);
    return () => onTyped?.(false);
  }, [typed, onTyped]);
  const named = custom || Boolean(editing) || Boolean(another);
  const name = named ? values.name.trim() || entry?.name || "MCP" : entry.name;
  const waiting = signIn && signIn.status !== "failed";
  const slack = entry?.slack_scopes;
  const dropbox = entry?.id === "dropbox";
  const needsClient = Boolean(signIn?.needsClient || entry?.needs_client || ((slack || dropbox) && editing?.oauth_client_id));
  const newSlack = !editing && !another?.from.oauth_client_id && slack;
  const accessChanged = Boolean(editing && values.slackPermissions && slackPermissionsChanged(editing, values.slackPermissions));
  const url = completeConnectorUrl(values.url);
  const urlOk = /^https?:\/\//i.test(url) && canParseUrl(url);
  const invalidUrl = urlTouched && Boolean(values.url.trim()) && !urlOk;
  const keepsSavedToken = Boolean(
    custom && editing && editingHeader && values.auth === "token" &&
      values.tokenHeader === editingHeader[0] && values.url.trim() === editing.url,
  );
  const canSubmit =
    !busy &&
    !waiting &&
    (!named || values.name.trim().length > 0) &&
    (!custom || urlOk) &&
    (values.auth !== "token" || values.token.trim().length > 0 || keepsSavedToken) &&
    connectorClientReady(values, needsClient, entry, editing ?? another?.from ?? null);
  const hasFields = newSlack ? slackAppOpened : named || needsClient || Boolean(slack) || values.auth === "token";
  const guidedToken = entry?.id === "discord" || entry?.id === "github" || entry?.id === "telegram";
  const guided = (dropbox && needsClient) || guidedToken;
  const tokenLabel = entry?.id === "discord" ? t("settings.connectors.discordBotToken") : t("settings.connectors.token");
  const tokenField = (
    <SecretInput
      id="connector-token"
      value={values.token}
      placeholder={keepsSavedToken ? t("settings.connectors.saved") : tokenLabel}
      token
      onChange={(token) => set({ token })}
    />
  );
  const clientFields = (
    <>
      <FieldRow stacked id="connector-client-id" label="Client ID">
        {custom && (
          <button type="button" className="text-xs underline"
            disabled={busy || waiting || !!values.clientId.trim() || !!values.clientSecret}
            onClick={() => set({clientId: "{callback-origin}"})}>
            Use the callback origin for Home Assistant
          </button>
        )}
        <Input
          id="connector-client-id"
          value={values.clientId}
          autoComplete="off"
          onPaste={(event) => {
            if (!slack) return;
            const text = event.clipboardData.getData("text");
            if (!/[\r\n]/.test(text) && !/client secret/i.test(text)) return;
            event.preventDefault();
            const pair = parseSlackCredentials(text);
            if (pair) set(pair);
            else toast.error(t("settings.connectors.slackSetup"));
          }}
          spellCheck={false}
          onChange={(event) => set({ clientId: event.target.value })}
          className="h-10 font-mono text-sm"
        />
      </FieldRow>
      <FieldRow
        stacked
        id="connector-client-secret"
        label={t("settings.connectors.secret")}
        description={editing?.has_oauth_client_secret ? t("settings.connectors.saved") : undefined}
      >
        <SecretInput
          id="connector-client-secret"
          value={values.clientSecret}
          onChange={(clientSecret) => set({ clientSecret })}
        />
      </FieldRow>
    </>
  );
  const title = editing
    ? `${t("settings.apiKeys.audioApi.edit")} · ${editing.display_name}`
    : custom ? t("settings.connectors.custom") : another ? `${entry.name} · ${t("settings.connectors.addAccount")}` : entry.name;

  return (
    <div className={cn("@container flex shrink-0 flex-col gap-5", !popup && "-mt-3 pb-6")} data-connector-connect={entry?.id ?? "custom"}>
      {popup
        ? <FlowHead title={title} description={t("settings.connectors.aboutServers")} />
        : <SubpageHeader onBack={newSlack && slackAppOpened && !waiting ? () => setSlackAppOpened(false) : onBack} />}
      <form
        id={formId}
        className={cn("flex w-full flex-col gap-5", !popup && "max-w-[calc(640px*var(--ui-space-scale,1))]")}
        onSubmit={(event) => {
          event.preventDefault();
          const icon = { icon: iconDraft, iconShape: shapeDraft };
          if (canSubmit) onConnect(custom ? { ...values, url, ...icon } : { ...values, ...icon });
        }}
      >
        {!popup && <div className="flex items-start gap-3.5">
          <CustomIconPicker
            src={shownIcon}
            shape={shapeDraft ?? storedShape}
            onSrc={setIconDraft}
            onShape={setShapeDraft}
            label="Change app icon"
            className="size-12"
            fallbackClassName="rounded-[10px]"
            fallback={
              <span className="flex size-full items-center justify-center rounded-[10px] border border-border/70 bg-muted/40 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
                {entry ? (
                  <ConnectorLogo connectorId={entry.id} name={entry.name} className="size-6" />
                ) : (
                  <HugeiconsIcon icon={ConnectorPlugIcon} className="size-6 text-muted-foreground" />
                )}
              </span>
            }
          />
          <div className="flex min-w-0 flex-col gap-1">
            <h1 className="font-heading text-xl font-semibold [overflow-wrap:anywhere]">{title}</h1>
            <p className="text-sm leading-relaxed text-muted-foreground">
              {newSlack
                ? t(slackAppOpened ? "settings.connectors.slackSetup" : "settings.connectors.slackPublic")
                : entry?.description ?? t("settings.connectors.customHint")}
            </p>
            {entry && !newSlack && !dropbox && !guidedToken && <ConnectorAddress url={entry.url} docs={entry.docs_url} />}
          </div>
        </div>}

        {hasFields && !(dropbox && waiting) && (
          <fieldset
            disabled={busy || Boolean(waiting)}
            className="flex min-w-0 flex-col gap-5"
          >
            {custom && kindSwitch?.(values.name, more)}
            {named && (
              <FieldRow stacked id="connector-name" label={t("settings.apiKeys.columnName")}>
                <Input
                  id="connector-name"
                  value={values.name}
                  autoFocus={popup && !values.name && focusesFields()}
                  placeholder={entry?.name ?? (popup ? t("settings.connectors.namePlaceholder") : "MCP")}
                  onChange={(event) => set({ name: event.target.value })}
                  className="h-10 text-sm"
                />
              </FieldRow>
            )}
            {dropbox && needsClient && (
              <ol className="divide-y divide-border/60 rounded-xl border border-border/80 px-5 @max-[420px]:px-3.5 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
                <SetupStep n={1} title="Dropbox App Console"
                  link={{ label: t("shell.search.footer.open"), url: "https://www.dropbox.com/developers/apps/create" }}>
                  <p>{entry.client_hint}</p>
                </SetupStep>
                <SetupStep n={2} title="Dropbox App key">
                  <label className="sr-only" htmlFor="connector-client-id">Dropbox App key</label>
                  <Input
                    id="connector-client-id" value={values.clientId} autoComplete="off" spellCheck={false}
                    onChange={(event) => set({ clientId: event.target.value })}
                    className="h-10 font-mono text-sm text-foreground"
                  />
                </SetupStep>
              </ol>
            )}
            {guidedToken && entry.token_url && (
              <ol className="divide-y divide-border/60 rounded-xl border border-border/80 px-5 @max-[420px]:px-3.5 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
                <SetupStep n={1} title={entry.id === "discord" ? "Discord Developer Portal" : entry.id === "telegram" ? "Telegram · BotFather" : "GitHub · Fine-grained token"}
                  link={{ label: t(entry.id === "github" ? "settings.connectors.create" : "shell.search.footer.open"), url: entry.token_url }}>
                  <p>{entry.token_hint}</p>
                </SetupStep>
                <SetupStep n={2} title={tokenLabel}>
                  <label className="sr-only" htmlFor="connector-token">{tokenLabel}</label>
                  {tokenField}
                </SetupStep>
              </ol>
            )}
            {newSlack && new URL(connectorCallbackUrl()).hostname.endsWith(".trycloudflare.com") && (
              <p className="text-xs text-muted-foreground">{t("settings.connectors.temporaryRedirect", { provider: entry?.name ?? "" })}</p>
            )}
            {editing && slack && values.slackPermissions && (
              <SlackSetup
                groups={slack}
                selected={values.slackPermissions}
                onChange={(slackPermissions) => set({ slackPermissions })}
                personal={needsClient}
                changed={accessChanged}
                callback={connectorCallbackUrl()}
              />
            )}
            {custom && (
              <>
                <FieldRow stacked id="connector-url" label="MCP URL">
                  <Input
                    id="connector-url"
                    inputMode="url"
                    autoCapitalize="none"
                    autoCorrect="off"
                    aria-invalid={invalidUrl}
                    aria-describedby={invalidUrl ? "connector-url-error" : undefined}
                    onBlur={() => {
                      setUrlTouched(true);
                      if (url !== values.url) set({ url });
                    }}
                    value={values.url}
                    placeholder="https://example.com/mcp"
                    spellCheck={false}
                    onChange={(event) => {
                      const next = event.target.value;
                      if (signIn?.status === "failed" && completeConnectorUrl(next) !== url) {
                        onCancelSignIn();
                      }
                      set({ url: next });
                    }}
                    className="h-10 font-mono text-sm"
                  />
                  {invalidUrl && (
                    <p id="connector-url-error" role="alert" className="mt-1.5 text-xs text-destructive">
                      {t("browser.capture.siteInvalid")}
                    </p>
                  )}
                </FieldRow>
                <FieldRow
                  stacked
                  id="connector-auth"
                  label={t("settings.connectors.authentication")}
                  description={
                    values.auth === "none" && editingHeader
                      ? `${t("common.delete")} ${t("settings.connectors.header")} · ${editingHeader[0]}`
                      : undefined
                  }
                >
                  <Select
                    value={values.auth}
                    onValueChange={(value) => set({ auth: value as ConnectorAuth })}
                  >
                    <SelectTrigger id="connector-auth" className="h-10 w-full text-sm">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="oauth">OAuth 2.0</SelectItem>
                      <SelectItem value="token">{t("settings.connectors.token")}</SelectItem>
                      <SelectItem value="none">{t("settings.profile.noneLabel")}</SelectItem>
                    </SelectContent>
                  </Select>
                </FieldRow>
                {!guided && values.auth === "token" && (
                  <FieldRow stacked id="connector-header" label={t("settings.connectors.header")}>
                    <Input
                      id="connector-header"
                      value={values.tokenHeader}
                      spellCheck={false}
                      onChange={(event) => set({ tokenHeader: event.target.value })}
                      className="h-10 font-mono text-sm"
                    />
                  </FieldRow>
                )}
              </>
            )}

            {!guided && values.auth === "token" && (
              <FieldRow
                stacked
                id="connector-token"
                label={t("settings.connectors.token")}
                description={
                  <>
                    {custom ? "Bearer sk-…" : (entry?.token_hint ?? "")}
                    {entry?.token_url && (
                      <>
                        {" "}
                        <button
                          type="button"
                          onClick={() => openExternalLink(entry.token_url ?? "")}
                          className="inline-flex items-center gap-0.5 rounded-sm font-medium text-foreground underline-offset-2 hover:underline"
                        >
                          {t("settings.connectors.create")}
                          <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
                        </button>
                      </>
                    )}
                  </>
                }
              >
                {tokenField}
              </FieldRow>
            )}

            {!guided && values.auth === "oauth" && (needsClient || custom) && (
              <>
                {custom && (
                  <button
                    type="button"
                    aria-expanded={showAdvanced}
                    onClick={() => setShowAdvanced(!showAdvanced)}
                    className="flex items-center gap-1 self-start rounded-sm text-start text-sm font-medium text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  >
                    {t("settings.chat.groups.advanced.title")}
                    <HugeiconsIcon
                      icon={ChevronDownStandardIcon}
                      className={showAdvanced ? "size-3.5 transition-transform" : "size-3.5 -rotate-90 transition-transform rtl:rotate-90"}
                    />
                  </button>
                )}
                {(needsClient || showAdvanced) && (
                  <>
                    {entry?.client_hint && (
                      <p className="text-sm leading-relaxed text-muted-foreground">
                        {entry.client_hint}
                      </p>
                    )}
                    {!slack && (
                      <FieldRow stacked id="connector-redirect" label={t("settings.connectors.redirect")}>
                        <CopyField id="connector-redirect" value={connectorCallbackUrl()} />
                      </FieldRow>
                    )}
                    {clientFields}
                  </>
                )}
              </>
            )}
          </fieldset>
        )}

        {error && <ConnectorError>{error}</ConnectorError>}

        {waiting && signIn ? (
          <SignInWaiting name={name} state={signIn} onReopen={onReopen} onCancel={onCancelSignIn} />
        ) : newSlack ? (
          <div className="flex justify-start">
            {needsClient && !slackAppOpened ? (
              <Button
                key="create-slack-app"
                type="button"
                variant="primary"
                size="sm"
                disabled={busy}
                onClick={() => {
                  openExternalLink(slackAppSetup(connectorCallbackUrl(), newSlack, []).url);
                  setSlackAppOpened(true);
                }}
              >
                {t("settings.connectors.slackCreate")}
                <HugeiconsIcon icon={ArrowUpRight01Icon} data-icon="inline-end" />
              </Button>
            ) : (
              <Button type="submit" variant="primary" size="sm" disabled={!canSubmit} data-connector-submit="">
                {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
                {t("settings.connectors.slackConnect")}
              </Button>
            )}
          </div>
        ) : (
          <FlowActions start={footerStart}>
              {!popup && (
                <Button type="button" variant="outline" size="sm" onClick={onBack} disabled={busy}>
                  {t("common.cancel")}
                </Button>
              )}
              <Button type="submit" form={formId} variant="primary" size={popup ? "default" : "sm"} disabled={!canSubmit} data-connector-submit="">
                {busy ? <Spinner className="size-3.5" data-icon="inline-start" /> : null}
                {editing && !accessChanged
                  ? t("common.save")
                  : !editing
                    ? t("settings.connectors.add")
                    : values.auth === "oauth"
                      ? t("settings.connectors.signIn")
                      : t("settings.connectors.connect")}
              </Button>
          </FlowActions>
        )}
      </form>
    </div>
  );
}
