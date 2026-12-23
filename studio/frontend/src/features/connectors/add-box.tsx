// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { useNativeFileDrop } from "@/features/native-intents";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { createMcpServer, listMcpServers, testMcpServer, updateMcpServer, type McpServerConfig } from "@/features/chat";
import { type McpPasteServer, parseMcpPaste } from "@/features/chat/api/mcp-servers-api";
import {
  type SkillImportSource,
  type SkillPreview,
  type SkillRecord,
  importSkills,
  previewSkills,
} from "@/features/chat/api/skills-api";
import { cn } from "@/lib/utils";
import { Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { filledHeaders, githubLink, looksLikeSkill, suggestedConfig, tokenHeader } from "./add-box-model";
import { SecretInput } from "./connector-connect";
import { ConnectorError, FieldRow } from "./connector-layout";

type Found =
  | { kind: "apps"; drafts: McpPasteServer[]; errors: string[] }
  | { kind: "skills"; source: SkillImportSource; skills: SkillPreview[] };

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

const FILE_TYPES = ".json,.jsonc,.toml,.zip,.skill,.md";

const CARD =
  "flex flex-col gap-3 rounded-xl border border-border/80 p-4 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]";

export function DraftCard({ draft, only, suggested, onAdded, onSignIn, onDismiss }: {
  draft: McpPasteServer;
  only: boolean;
  suggested?: boolean;
  onAdded: (server: McpServerConfig, toolCount: number | null) => void;
  onSignIn: (draft: McpPasteServer) => void;
  onDismiss: () => void;
}) {
  const t = useT();
  const [name, setName] = useState(draft.name);
  const [values, setValues] = useState<Record<string, string>>({});
  const [wants, setWants] = useState<"sign-in" | "token" | null>(draft.use_oauth ? "sign-in" : null);
  const [token, setToken] = useState("");
  const [secret, setSecret] = useState(draft.client_secret ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const complete = draft.missing.every((key) => values[key]?.trim()) && (wants !== "token" || token.trim()) && (!draft.needs_secret || secret.trim());

  async function add(untested = false) {
    setBusy(true);
    setError(null);
    try {
      const headers = {
        ...filledHeaders(draft, values),
        ...(wants === "token" ? tokenHeader(token) : {}),
      };
      const sent = Object.keys(headers).length ? headers : undefined;
      let toolCount: number | null = null;
      if (!untested && !draft.turned_off) {
        const probe = await testMcpServer({ url: draft.url, headers: sent });
        if (!probe.ok) {
          if (probe.offers_sign_in) setWants("sign-in");
          else if (probe.needs_token) setWants("token");
          else {
            setError(probe.error ?? t("settings.connectors.failed"));
            setFailed(true);
          }
          return;
        }
        toolCount = probe.tool_count;
      }
      const saved = draft.exists && (await listMcpServers()).find(
        (server) => server.display_name === draft.name && server.url === draft.url,
      );
      onAdded(
        saved
          ? await updateMcpServer(saved.id, sent ? { headers: sent } : {})
          : await createMcpServer({
              displayName: name.trim() || draft.name, url: draft.url, headers: sent,
              disabledTools: draft.disabled_tools, allowedTools: draft.allowed_tools,
              isEnabled: !draft.turned_off,
            }),
        toolCount,
      );
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setBusy(false);
    }
  }

  const started = useRef(false);
  useEffect(() => {
    if (started.current || suggested || !only || draft.local || draft.turned_off || draft.use_oauth || draft.missing.length || draft.exists) return;
    started.current = true;
    void add();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the card appears
  }, []);

  return (
    <form
      data-add-draft={draft.name}
      className={CARD}
      onSubmit={(event) => {
        event.preventDefault();
        if (busy || !complete) return;
        if (wants === "sign-in") onSignIn({ ...draft, name: name.trim() || draft.name, headers: filledHeaders(draft, values), client_secret: secret.trim() || null });
        else void add();
      }}
    >
      <div className="flex flex-wrap items-center gap-3">
        <Input
          aria-label={t("settings.apiKeys.columnName")}
          value={name}
          disabled={busy || draft.exists}
          onChange={(event) => setName(event.target.value)}
          className="h-9 min-w-40 flex-1 text-sm font-medium"
        />
        <span className="min-w-0 truncate text-xs text-muted-foreground" title={draft.program}>
          {draft.local ? t("settings.connectors.runsHere", { program: draft.program }) : draft.program}
        </span>
      </div>
      {suggested && (
        <code className="max-h-32 overflow-auto rounded-lg bg-muted px-3 py-2 text-xs break-all whitespace-pre-wrap" data-suggested-config="">{suggestedConfig(draft)}</code>
      )}
      {draft.exists && <p className="text-xs text-muted-foreground">{t("settings.connectors.alreadyAdded")}</p>}
      {draft.missing.map((key, index) => (
        <FieldRow key={key} stacked id={`draft-${draft.name}-${index}`} label={key}>
          <SecretInput
            id={`draft-${draft.name}-${index}`}
            value={values[key] ?? ""}
            onChange={(value) => setValues((current) => ({ ...current, [key]: value }))}
          />
        </FieldRow>
      ))}
      {wants === "token" && (
        <FieldRow stacked id="draft-token" label={t("settings.connectors.token")} description={t("settings.connectors.tokenNeeded")}>
          <SecretInput id="draft-token" token value={token} onChange={setToken} />
        </FieldRow>
      )}
      {draft.needs_secret && (
        <FieldRow stacked id="draft-secret" label={t("settings.connectors.secret")}>
          <SecretInput id="draft-secret" value={secret} onChange={setSecret} />
        </FieldRow>
      )}
      {wants === "sign-in" && <p className="text-sm text-muted-foreground">{t("settings.connectors.signInNeeded")}</p>}
      {error && <ConnectorError>{error}</ConnectorError>}
      <div className="flex justify-end gap-2">
        <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={onDismiss}>{t("common.cancel")}</Button>
        {failed && (
          <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => void add(true)}>
            {t("settings.connectors.addAnyway")}
          </Button>
        )}
        <Button type="submit" size="sm" variant="primary" disabled={busy || !complete} data-add-submit="">
          {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
          {wants === "sign-in" ? t("settings.connectors.signIn")
            : failed ? t("desktopStartup.retry")
              : draft.exists ? t("settings.connectors.replaceKey") : t("settings.connectors.add")}
        </Button>
      </div>
    </form>
  );
}

function SkillPicker({ source, skills, onAdded, onDismiss }: {
  source: SkillImportSource;
  skills: SkillPreview[];
  onAdded: (skills: SkillRecord[]) => void;
  onDismiss: () => void;
}) {
  const t = useT();
  const usable = skills.filter((skill) => !skill.error);
  const [picked, setPicked] = useState<ReadonlySet<string>>(
    () => new Set(usable.length <= 3 ? usable.map((skill) => skill.name) : []),
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const replaces = usable.some((skill) => skill.exists && picked.has(skill.name));

  async function add() {
    setBusy(true);
    setError(null);
    try {
      const { imported, failed } = await importSkills(source, [...picked], replaces);
      if (failed.length) setError(failed.map((failure) => `${failure.name}: ${failure.error}`).join("\n"));
      if (imported.length) {
        toast.success(t(imported.length === 1 ? "skills.importedOne" : "skills.importedMany", { count: imported.length }));
      }
      if (!failed.length) onAdded(imported);
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className={CARD} data-add-skills="">
      <ul className="flex max-h-80 flex-col gap-1 overflow-y-auto">
        {skills.map((skill) => (
          <li key={skill.name}>
            <label className={cn("flex items-start gap-3 rounded-lg px-2 py-2", skill.error ? "opacity-70" : "cursor-pointer hover:bg-muted/50")}>
              <Checkbox
                className="mt-0.5"
                disabled={busy || Boolean(skill.error)}
                checked={picked.has(skill.name)}
                onCheckedChange={(on) => setPicked((current) => {
                  const next = new Set(current);
                  if (on === true) next.add(skill.name);
                  else next.delete(skill.name);
                  return next;
                })}
              />
              <span className="flex min-w-0 flex-col gap-0.5">
                <span className="text-sm font-medium">{skill.name}</span>
                <span className={cn("line-clamp-2 text-xs", skill.error ? "text-destructive" : "text-muted-foreground")}>
                  {skill.error ?? skill.description}
                </span>
                {!skill.error && (skill.exists || skill.scripts > 0) && (
                  <span className="text-xs text-muted-foreground">
                    {[
                      skill.exists && t("settings.connectors.replacesYours"),
                      skill.scripts > 0 && t("settings.connectors.hasScripts", { count: skill.scripts }),
                    ].filter(Boolean).join(" · ")}
                  </span>
                )}
              </span>
            </label>
          </li>
        ))}
      </ul>
      {error && <ConnectorError><span className="whitespace-pre-line">{error}</span></ConnectorError>}
      <div className="flex justify-end gap-2">
        <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={onDismiss}>{t("common.cancel")}</Button>
        <Button type="button" size="sm" variant="primary" disabled={busy || picked.size === 0} onClick={() => void add()} data-add-submit="">
          {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
          {replaces ? t("settings.connectors.addOrReplace", { count: picked.size }) : t("settings.connectors.addCount", { count: picked.size })}
        </Button>
      </div>
    </div>
  );
}

export type AddBoxMode = "server" | "github" | "file";

const EXAMPLE = {
  server: "npx -y @modelcontextprotocol/server-github",
  github: "https://github.com/owner/repo",
};

export function AddBox({ mode, onAdded, onSignIn, onSkillsAdded, onByHand }: {
  mode: AddBoxMode;
  onAdded: (server: McpServerConfig, toolCount: number | null, last: boolean) => void;
  onSignIn: (draft: McpPasteServer) => void;
  onSkillsAdded: (skills: SkillRecord[]) => void;
  onByHand: () => void;
}) {
  const t = useT();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [found, setFound] = useState<Found | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const attempt = useRef(0);
  async function read(task: () => Promise<Found>) {
    const mine = ++attempt.current;
    setBusy(true);
    setError(null);
    setFound(null);
    try {
      const next = await task();
      if (attempt.current !== mine) return;
      const nothing = next.kind === "apps" ? !next.drafts.length : !next.skills.length;
      if (nothing) setError(next.kind === "apps" ? next.errors.join("\n") || t("settings.connectors.nothingFound") : t("settings.connectors.noSkillsThere"));
      else setFound(next);
    } catch (cause) {
      if (attempt.current === mine) setError(errorText(cause));
    } finally {
      if (attempt.current === mine) setBusy(false);
    }
  }

  const readSkills = (source: SkillImportSource) =>
    read(async () => ({ kind: "skills", source, skills: await previewSkills(source) }));
  const readApps = (config: string) =>
    read(async () => {
      const { servers, errors } = await parseMcpPaste(config);
      return { kind: "apps", drafts: servers, errors };
    });

  function submit() {
    const pasted = text.trim();
    if (!pasted || busy) return;
    const kind = looksLikeSkill(pasted) || (mode === "github" && "link");
    if (kind === "link") void readSkills(githubLink(pasted));
    else if (kind === "file") void readSkills(new File([pasted], "SKILL.md", { type: "text/markdown" }));
    else void readApps(pasted);
  }

  async function open(picked: File | undefined) {
    if (!picked || busy) return;
    if (/\.(json|jsonc|toml)$/i.test(picked.name)) void readApps(await picked.text());
    else void readSkills(picked);
  }

  function clear() {
    attempt.current += 1;
    setFound(null);
    setError(null);
    setText("");
  }

  const { ref: dropRef, dragging, dragHandlers } = useNativeFileDrop({
    accept: FILE_TYPES,
    multiple: false,
    disabled: busy,
    onFiles: ([picked]) => void open(picked),
  });

  return (
    <section className="flex min-w-0 flex-col gap-3" data-add-box={mode} ref={dropRef} {...dragHandlers}>
      <input
        ref={file}
        type="file"
        accept={FILE_TYPES}
        className="hidden"
        onChange={(event) => {
          const picked = event.target.files?.[0];
          event.target.value = "";
          void open(picked);
        }}
      />
      {found ? null : mode === "file" ? (
        <button
          type="button"
          disabled={busy}
          onClick={() => file.current?.click()}
          className={cn(
            "flex flex-col items-center gap-2 rounded-2xl border border-dashed border-border px-6 py-10 text-center transition-colors hover:bg-muted/50 focus-visible:border-ring focus-visible:outline-none",
            dragging && "border-ring bg-muted/50",
          )}
        >
          {busy ? <Spinner className="size-5" /> : <HugeiconsIcon icon={Upload01Icon} className="size-5 text-muted-foreground" />}
          <span className="text-sm font-medium">{t("settings.connectors.dropFile")}</span>
          <span className="text-xs text-muted-foreground">{t("settings.connectors.fileHint")}</span>
        </button>
      ) : (
        <form
          className="flex flex-col gap-3"
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
        >
          <Textarea
            autoFocus={true}
            data-reload-snapshot-sensitive={true}
            value={text}
            rows={mode === "server" ? 4 : 1}
            spellCheck={false}
            aria-label={t(mode === "server" ? "settings.connectors.pasteLabel" : "settings.connectors.importGithub")}
            placeholder={EXAMPLE[mode]}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                submit();
              }
            }}
            className={cn("max-h-60 resize-none rounded-xl text-sm", mode === "server" ? "min-h-24" : "min-h-9", dragging && "border-ring")}
          />
          <div className="flex items-center justify-end gap-2">
            {mode === "server" && (
              <Button type="button" variant="ghost" className="me-auto -ms-2 text-muted-foreground" onClick={onByHand} data-add-by-hand="">
                {t("settings.connectors.byHand")}
              </Button>
            )}
            <Button type="submit" variant="primary" disabled={busy || !text.trim()} data-add-read="">
              {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
              {t("settings.connectors.next")}
            </Button>
          </div>
        </form>
      )}
      {error && <ConnectorError><span className="whitespace-pre-line">{error}</span></ConnectorError>}
      {found?.kind === "apps" && (
        <>
          {found.drafts.map((draft, index) => (
            <DraftCard
              key={`${draft.name}:${draft.url}:${index}`}
              draft={draft}
              only={found.drafts.length === 1}
              onAdded={(server, toolCount) => {
                const rest = found.drafts.filter((other) => other !== draft);
                if (rest.length) setFound({ ...found, drafts: rest });
                else clear();
                onAdded(server, toolCount, rest.length === 0);
              }}
              onSignIn={(ready) => {
                clear();
                onSignIn(ready);
              }}
              onDismiss={() => {
                const rest = found.drafts.filter((other) => other !== draft);
                if (rest.length) setFound({ ...found, drafts: rest });
                else clear();
              }}
            />
          ))}
          {found.errors.length > 0 && (
            <p className="whitespace-pre-line text-xs text-muted-foreground">{found.errors.join("\n")}</p>
          )}
        </>
      )}
      {found?.kind === "skills" && (
        <SkillPicker
          source={found.source}
          skills={found.skills}
          onDismiss={clear}
          onAdded={(added) => {
            clear();
            onSkillsAdded(added);
          }}
        />
      )}
    </section>
  );
}
