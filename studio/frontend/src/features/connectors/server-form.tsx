// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { FlowActions, FlowHead, focusesFields, useInFlow } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { SegmentedControl } from "@/components/segmented-control";
import { createMcpServer, decodeMcpStdioCommand, testMcpServer, updateMcpServer, type McpServerConfig } from "@/features/chat";
import { changedImageMappings } from "@/features/chat/api/mcp-image";
import {
  DEFAULT_MCP_OAUTH_CALLBACK_HOST,
  encodeMcpStdioCommand,
  type McpImageInputMapping,
  type McpOauthCallbackHost,
} from "@/features/chat/api/mcp-servers-api";
import { McpImageMappings } from "@/features/chat/mcp-image-mappings";
import { createMcpStdioSnapshot, resolveMcpStdioUrl, type McpStdioSnapshot } from "@/features/chat/mcp-server-form";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { ClipboardPasteIcon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { errorText } from "./connect-draft";
import { SecretInput } from "./connector-connect";
import { ConnectorError, FieldRow, SubpageHeader } from "./connector-layout";
import { isLocalServer } from "./connector-model";

const FOLDER_VARIABLE = "UNSLOTH_MCP_FOLDER";

type Row = { id: string; key: string; value: string };

let rowIds = 0;
const newRow = (key = "", value = ""): Row => ({ id: `row-${++rowIds}`, key, value });

function ListHeading({ label, add, disabled, onAdd }: {
  label: string;
  add: string;
  disabled: boolean;
  onAdd: () => void;
}) {
  return (
    <div className="flex items-center justify-between">
      <Label className="text-sm">{label}</Label>
      <Button type="button" variant="ghost" size="sm" onClick={onAdd} disabled={disabled}>
        <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />
        {add}
      </Button>
    </div>
  );
}

function RemoveRow({ label, disabled, onRemove }: { label: string; disabled: boolean; onRemove: () => void }) {
  return (
    <Button type="button" variant="ghost" size="icon" onClick={onRemove} disabled={disabled} aria-label={label}>
      <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
    </Button>
  );
}

export type ServerKind = "local" | "remote";

export function ServerKindSwitch({ value, onChange }: { value: ServerKind; onChange: (value: ServerKind) => void }) {
  const t = useT();
  return (
    <SegmentedControl
      value={value}
      onValueChange={onChange}
      ariaLabel={t("settings.connectors.serverKind")}
      className="w-fit max-w-full dark:!bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] [&>label]:flex-initial [&>label>span]:px-4"
      options={[
        { value: "local", label: t("settings.connectors.kindLocal") },
        { value: "remote", label: t("settings.connectors.kindRemote") },
      ]}
    />
  );
}

export function PasteField({ onPaste, onTyped }: { onPaste: (config: string) => void; onTyped: (typed: boolean) => void }) {
  const t = useT();
  const hint = useId();
  const [text, setText] = useState("");
  const typed = Boolean(text.trim());
  useLayoutEffect(() => {
    onTyped(typed);
    return () => onTyped(false);
  }, [typed, onTyped]);
  const read = (config: string) => config.trim() && onPaste(config);
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <div className="flex gap-2">
          <div className="relative min-w-0 flex-1">
            <HugeiconsIcon
              icon={ClipboardPasteIcon}
              aria-hidden={true}
              className="pointer-events-none absolute start-3.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
            />
            <Input
              data-flow-focus=""
              data-paste-field=""
              data-reload-snapshot-sensitive={true}
              value={text}
              spellCheck={false}
              autoComplete="off"
              aria-label={t("settings.connectors.pasteLabel")}
              placeholder={t("settings.connectors.pasteAny")}
              onChange={(event) => setText(event.target.value)}
              onPaste={(event) => {
                const pasted = event.clipboardData.getData("text");
                if (text.trim() || !pasted.trim()) return;
                event.preventDefault();
                read(pasted);
              }}
              onKeyDown={(event) => {
                if (event.key !== "Enter" || event.nativeEvent.isComposing)
                  return;
                event.preventDefault();
                read(text);
              }}
              className="h-11 ps-10 text-sm text-ellipsis"
              aria-describedby={typed ? hint : undefined}
            />
          </div>
          {typed && (
            <Button
              type="button"
              variant="dark"
              className="h-11 px-5"
              onClick={() => read(text)}
              data-paste-read=""
            >
              {t("settings.connectors.reviewServer")}
              <HugeiconsIcon icon={ChevronRightStandardIcon} data-icon="inline-end" className="rtl:rotate-180" />
            </Button>
          )}
        </div>
        {typed && (
          <p id={hint} className="text-xs text-pretty text-muted-foreground">
            {t("settings.connectors.reviewHint", { connect: t("settings.connectors.connect") })}
          </p>
        )}
      </div>
      <div className="flex items-center gap-3 text-xs text-muted-foreground before:h-px before:flex-1 before:bg-border/60 after:h-px after:flex-1 after:bg-border/60">
        {t("settings.connectors.orByHand")}
      </div>
    </div>
  );
}

export function ServerForm({ server, startName = "", kindSwitch, footerStart, onTyped, onPasteConfig, onBack, onSaved }: {
  server: McpServerConfig | null;
  startName?: string;
  kindSwitch?: (name: string, more: boolean) => ReactNode;
  footerStart?: ReactNode;
  onTyped?: (typed: boolean) => void;
  onPasteConfig?: (config: string) => void;
  onBack: () => void;
  onSaved: (server: McpServerConfig) => void;
}) {
  const t = useT();
  const popup = useInFlow();
  const formId = useId();
  const local = !server || isLocalServer(server);
  const saved = server?.headers ?? {};
  const [name, setName] = useState(server?.display_name ?? startName);
  const [address, setAddress] = useState(local ? "" : (server?.url ?? ""));
  const [args, setArgs] = useState<Row[]>([]);
  const [snapshot, setSnapshot] = useState<McpStdioSnapshot | null>(null);
  const [folder, setFolder] = useState(saved[FOLDER_VARIABLE] ?? "");
  const [pairs, setPairs] = useState<Row[]>(() =>
    Object.entries(saved).filter(([key]) => key !== FOLDER_VARIABLE).map(([key, value]) => newRow(key, value)),
  );
  const [useOauth, setUseOauth] = useState(server?.use_oauth ?? false);
  const [clientId, setClientId] = useState(server?.oauth_client_id ?? "");
  const [clientSecret, setClientSecret] = useState("");
  const [callbackHost, setCallbackHost] = useState<McpOauthCallbackHost>(
    server?.oauth_callback_host ?? DEFAULT_MCP_OAUTH_CALLBACK_HOST,
  );
  const [images, setImages] = useState<McpImageInputMapping[]>(server?.image_input_mappings ?? []);
  const [reading, setReading] = useState(Boolean(server) && local);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [failedTest, setFailedTest] = useState(false);
  const [edited, setEdited] = useState(false);

  const closed = useRef(false);
  useEffect(() => {
    closed.current = false;
    return () => {
      closed.current = true;
    };
  }, []);

  const more = [address, folder, ...args.map((row) => row.value), ...pairs.flatMap((row) => [row.key, row.value])].some((text) => text.trim());
  const typed = more || Boolean(name.trim());
  useLayoutEffect(() => {
    onTyped?.(typed);
    return () => onTyped?.(false);
  }, [typed, onTyped]);

  const savedUrl = server?.url;
  useEffect(() => {
    if (!local || !savedUrl) return;
    let stopped = false;
    decodeMcpStdioCommand(savedUrl)
      .then((decoded) => {
        if (stopped) return;
        setAddress(decoded.command);
        setArgs((decoded.arguments ?? []).map((value) => newRow("", value)));
        setSnapshot(createMcpStdioSnapshot(savedUrl, decoded.command, decoded.arguments ?? []));
      })
      .catch((cause) => !stopped && setError(errorText(cause)))
      .finally(() => !stopped && setReading(false));
    return () => {
      stopped = true;
    };
  }, [local, savedUrl]);

  const busy = reading || saving;
  const change = <T,>(set: (value: T) => void) => (value: T) => {
    set(value);
    setEdited(true);
    setFailedTest(false);
  };
  const changePairs = change(setPairs);
  const changeArgs = change(setArgs);
  const words = local
    ? { label: t("settings.connectors.envVars"), add: t("settings.connectors.addVar"), key: t("settings.connectors.varName"), value: t("settings.connectors.varValue"), remove: t("settings.connectors.removeVar") }
    : { label: t("settings.connectors.headers"), add: t("settings.connectors.addHeader"), key: t("settings.connectors.headerName"), value: t("settings.connectors.headerValue"), remove: t("settings.connectors.removeHeader") };

  const latest = useRef({ address, args });
  useEffect(() => { latest.current = { address, args }; }, [address, args]);

  // Guides print one line: "npx -y some-server". A path may hold spaces of its own, so only a bare or quoted name counts.
  async function splitCommand(): Promise<{ command: string; rest: string[] }> {
    const typed = { command: address.trim(), rest: args.map((row) => row.value) };
    if (server || args.length > 0 || !/^([\w.-]+|"[^"]+")\s+\S/.test(typed.command)) return typed;
    try {
      const { command, arguments: rest } = await decodeMcpStdioCommand(typed.command);
      if (latest.current.address === address && latest.current.args === args) {
        setAddress(command);
        setArgs((rest ?? []).map((value) => newRow("", value)));
      }
      return { command, rest: rest ?? [] };
    } catch {
      return typed;
    }
  }

  async function save(untested: boolean) {
    setSaving(true);
    setError(null);
    try {
      const entries = pairs.filter((row) => row.key.trim()).map((row) => [row.key.trim(), row.value]);
      if (local && folder.trim()) entries.push([FOLDER_VARIABLE, folder.trim()]);
      const headers = entries.length ? (Object.fromEntries(entries) as Record<string, string>) : null;
      let url = address.trim();
      if (local) {
        // Enter saves before blur has split the line.
        const { command, rest } = server ? { command: address, rest: args.map((row) => row.value) } : await splitCommand();
        const next = resolveMcpStdioUrl(command, rest, snapshot);
        url = next.kind === "reuse"
          ? next.url
          : (await encodeMcpStdioCommand({ command: next.command, arguments: next.arguments })).url;
      }
      const oauth = local ? false : useOauth;
      if ((edited || !server) && !oauth && !untested) {
        const probe = await testMcpServer({ url, headers: headers ?? undefined, serverId: server?.id });
        if (!probe.ok) {
          setFailedTest(true);
          setError(probe.reason ?? probe.error ?? t("settings.connectors.failed"));
          return;
        }
      }
      if (closed.current) return;
      if (!server) {
        onSaved(await createMcpServer({ displayName: name.trim(), url, headers: headers ?? undefined }));
        return;
      }
      onSaved(await updateMcpServer(server.id, {
        displayName: name.trim(),
        url: url === server.url ? undefined : url,
        headers,
        ...(oauth
          ? {
              useOauth: true,
              oauthClientId: clientId.trim() || null,
              oauthCallbackHost: callbackHost,
              ...(clientSecret ? { oauthClientSecret: clientSecret } : {}),
            }
          : server.use_oauth ? { useOauth: false } : {}),
        imageInputMappings: changedImageMappings(server.image_input_mappings ?? [], images),
      }));
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className={cn("@container flex shrink-0 flex-col gap-5", !popup && "-mt-3 pb-6")} data-server-form={server?.id ?? "new"}>
      {popup
        ? <FlowHead title={t("settings.connectors.custom")} description={t("settings.connectors.aboutServers")} />
        : <SubpageHeader onBack={onBack} parent={server?.display_name} />}
      <form
        id={formId}
        className={cn("flex w-full flex-col gap-5", !popup && "max-w-[calc(640px*var(--ui-space-scale,1))]")}
        aria-busy={busy}
        onSubmit={(event) => {
          event.preventDefault();
          if (!busy && name.trim() && address.trim()) void save(false);
        }}
      >
        {!popup && <h1 className="font-heading text-xl font-semibold">{t("settings.connectors.allSettings")}</h1>}
        {kindSwitch?.(name, more)}
        <FieldRow stacked id="server-name" label={t("settings.apiKeys.columnName")}>
          <Input id="server-name" value={name} disabled={busy} autoFocus={!server && !startName && focusesFields()} autoComplete="off" placeholder={server ? undefined : t("settings.connectors.namePlaceholder")} onChange={(event) => setName(event.target.value)} className="h-10 text-sm" />
        </FieldRow>
        <FieldRow stacked id="server-address" label={local ? t("settings.connectors.program") : "MCP URL"}>
          <Input
            id="server-address"
            value={address}
            disabled={busy}
            spellCheck={false}
            placeholder={server ? undefined : "python3 /path/to/server.py"}
            onBlur={() => void splitCommand()}
            onPaste={(event) => {
              const config = event.clipboardData.getData("text");
              if (!onPasteConfig || !/^\s*[[{]/.test(config)) return;
              event.preventDefault();
              onPasteConfig(config);
            }}
            onChange={(event) => change(setAddress)(event.target.value)}
            className="h-10 font-mono text-sm"
          />
        </FieldRow>
        {local && (
          <>
            <div className="grid gap-2">
              <ListHeading label={t("settings.connectors.args")} add={t("settings.connectors.addArg")} disabled={busy} onAdd={() => changeArgs([...args, newRow()])} />
              {args.map((row, index) => (
                <div key={row.id} className="flex items-center gap-2">
                  <Input
                    data-reload-snapshot-sensitive={true}
                    value={row.value}
                    disabled={busy}
                    aria-label={t("settings.connectors.argN", { n: index + 1 })}
                    spellCheck={false}
                    className="font-mono text-sm"
                    onChange={(event) =>
                      changeArgs(args.map((other) => (other.id === row.id ? { ...row, value: event.target.value } : other)))}
                  />
                  <RemoveRow
                    label={t("settings.connectors.removeArg", { n: index + 1 })}
                    disabled={busy}
                    onRemove={() => changeArgs(args.filter((other) => other.id !== row.id))}
                  />
                </div>
              ))}
            </div>
            <FieldRow stacked id="server-folder" label={t("settings.connectors.workFolder")} description={t("settings.connectors.workFolderHint")}>
              <Input
                id="server-folder"
                value={folder}
                disabled={busy}
                spellCheck={false}
                placeholder="/path/to/folder"
                onChange={(event) => change(setFolder)(event.target.value)}
                className="h-10 font-mono text-sm"
              />
            </FieldRow>
          </>
        )}
        <div className="grid gap-2">
          <ListHeading label={words.label} add={words.add} disabled={busy} onAdd={() => changePairs([...pairs, newRow()])} />
          {pairs.map((row) => (
            <div key={row.id} className="flex items-center gap-2">
              <Input
                value={row.key}
                disabled={busy}
                aria-label={words.key}
                placeholder={words.key}
                spellCheck={false}
                className="h-10 flex-1 font-mono text-sm"
                onChange={(event) =>
                  changePairs(pairs.map((other) => (other.id === row.id ? { ...row, key: event.target.value } : other)))}
              />
              <div className="min-w-0 flex-1" data-reload-snapshot-sensitive={true}>
                <SecretInput
                  id={row.id}
                  value={row.value}
                  placeholder={words.value}
                  onChange={(value) =>
                    changePairs(pairs.map((other) => (other.id === row.id ? { ...row, value } : other)))}
                />
              </div>
              <RemoveRow
                label={words.remove}
                disabled={busy}
                onRemove={() => changePairs(pairs.filter((other) => other.id !== row.id))}
              />
            </div>
          ))}
        </div>
        {!local && (
          <FieldRow label={t("settings.connectors.browserSignIn")}>
            <Switch checked={useOauth} disabled={busy} onCheckedChange={change(setUseOauth)} aria-label={t("settings.connectors.browserSignIn")} />
          </FieldRow>
        )}
        {!local && useOauth && (
          <>
            <FieldRow stacked id="server-client-id" label="Client ID">
              <button type="button" className="text-xs underline" disabled={busy || !!clientId.trim()}
                onClick={() => setClientId("{callback-origin}")}>Use the callback origin for Home Assistant</button>
              <Input id="server-client-id" value={clientId} disabled={busy} spellCheck={false} onChange={(event) => setClientId(event.target.value)} className="h-10 font-mono text-sm" />
            </FieldRow>
            <FieldRow
              stacked
              id="server-client-secret"
              label={t("settings.connectors.secret")}
              description={server?.has_oauth_client_secret ? t("settings.connectors.saved") : undefined}
            >
              <SecretInput id="server-client-secret" value={clientSecret} onChange={setClientSecret} />
            </FieldRow>
            {server?.oauth_flow !== "web" && (
              <FieldRow stacked id="server-callback" label={t("settings.connectors.returnsTo")}>
                <Select value={callbackHost} onValueChange={(value) => setCallbackHost(value as McpOauthCallbackHost)}>
                  <SelectTrigger id="server-callback" className="h-10 w-full text-sm" disabled={busy}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="127.0.0.1">127.0.0.1</SelectItem>
                    <SelectItem value="localhost">localhost</SelectItem>
                  </SelectContent>
                </Select>
              </FieldRow>
            )}
          </>
        )}
        {server && (
          <McpImageMappings
            serverId={server.id}
            value={images}
            onChange={setImages}
            disabled={busy}
            connectionUnsaved={edited}
          />
        )}
        {error && <ConnectorError>{error}</ConnectorError>}
        <FlowActions start={footerStart}>
          {!popup && (
            <Button type="button" variant="outline" size="sm" onClick={onBack} disabled={saving}>
              {t("common.cancel")}
            </Button>
          )}
          {failedTest && (
            <Button type="button" variant="outline" size={popup ? "default" : "sm"} disabled={busy || !name.trim() || !address.trim()} onClick={() => void save(true)} data-save-anyway="">
              {t("settings.connectors.saveAnyway")}
            </Button>
          )}
          <Button type="submit" form={formId} variant="primary" size={popup ? "default" : "sm"} disabled={busy || !name.trim() || !address.trim()}>
            {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
            {server ? t("common.save") : t("settings.connectors.add")}
          </Button>
        </FlowActions>
      </form>
    </div>
  );
}
