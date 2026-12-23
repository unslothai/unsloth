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
import {
  createMcpServer, listMcpServers, listMcpServerTools, testMcpServer, updateMcpServer, type McpServerConfig,
  type McpServerToolInfo,
} from "@/features/chat";
import { type McpPasteServer, parseMcpPaste } from "@/features/chat/api/mcp-servers-api";
import { normalizeMcpUrl } from "@/features/chat/mcp-server-url";
import { ReadyPanel, useTryInChat } from "@/features/chat/components/ready-panel";
import {
  type SkillImportSource,
  type SkillPreview,
  type SkillRecord,
  importSkills,
  previewSkills,
} from "@/features/chat/api/skills-api";
import { cn } from "@/lib/utils";
import { Download04Icon, Globe02Icon, LaptopIcon, SecurityCheckIcon, Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ComponentProps, type ReactNode, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { filledHeaders, githubLink, isSearch, listedApp, looksLikeSkill, matchesWords, suggestedConfig, tokenHeader } from "./add-box-model";
import { ConnectSteps } from "./connect-steps";
import { SecretInput } from "./connector-connect";
import { ConnectorGallery, type GalleryTile, TileSection } from "./connector-gallery";
import { AppIcon, AppIconFrame, ConnectorError, FieldRow, serverLogoId } from "./connector-layout";
import { isLocalServer } from "./connector-model";
import { type ServerPick, needsFolder, pickConfig, SERVER_PICKS } from "./server-picks";

type Found =
  | { kind: "apps"; drafts: McpPasteServer[]; errors: string[]; asked: boolean }
  | { kind: "skills"; source: SkillImportSource; skills: SkillPreview[] };

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

const FILE_TYPES = ".json,.jsonc,.toml,.zip,.skill,.md";

const CARD =
  "flex flex-col gap-3 rounded-xl border border-border/80 p-4 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]";

function Fact({ icon, children }: { icon: IconSvgElement; children: ReactNode }) {
  return (
    <li className="flex items-start gap-2.5 text-sm text-muted-foreground">
      <HugeiconsIcon icon={icon} aria-hidden={true} className="mt-0.5 size-4 shrink-0" />
      <span className="min-w-0 break-words">{children}</span>
    </li>
  );
}

export function DraftCard({ draft, only, suggested, pick, app, onAdded, onSignIn, onDismiss }: {
  draft: McpPasteServer;
  only: boolean;
  suggested?: boolean;
  pick?: ServerPick | null;
  app?: { name: string; id: string; open: () => void } | null;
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
  const [step, setStep] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const run = useRef(0);
  const busy = step !== null;
  const shownName = name.trim() || draft.name;
  const complete = draft.missing.every((key) => values[key]?.trim()) && (wants !== "token" || token.trim()) && (!draft.needs_secret || secret.trim());

  async function add(untested = false) {
    const mine = ++run.current;
    setStep(untested || draft.turned_off ? 1 : 0);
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
        if (run.current !== mine) return;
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
        setStep(1);
      }
      const saved = draft.exists && (await listMcpServers()).find(
        (server) => server.display_name === draft.name && server.url === draft.url,
      );
      onAdded(
        saved
          ? await updateMcpServer(saved.id, sent ? { headers: sent } : {})
          : await createMcpServer({
              displayName: shownName, url: draft.url, headers: sent,
              isEnabled: !draft.turned_off,
              disabledTools: draft.disabled_tools, allowedTools: draft.allowed_tools,
            }),
        toolCount,
      );
    } catch (cause) {
      if (run.current === mine) setError(errorText(cause));
    } finally {
      if (run.current === mine) setStep(null);
    }
  }

  const started = useRef(false);
  // Closing the dialog cancels, like the button.
  useEffect(() => () => {
    run.current += 1;
    started.current = false;
  }, []);
  useEffect(() => {
    if (started.current || suggested || !only || app || draft.local || draft.use_oauth || draft.missing.length || draft.exists || draft.turned_off) return;
    started.current = true;
    void add();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the card appears
  }, []);

  return (
    <form
      data-add-draft={draft.name}
      className={cn(CARD, "motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-2 motion-safe:duration-300")}
      onSubmit={(event) => {
        event.preventDefault();
        if (busy || !complete) return;
        if (wants === "sign-in") onSignIn({ ...draft, name: shownName, headers: filledHeaders(draft, values), client_secret: secret.trim() || null });
        else void add();
      }}
    >
      <div className="flex items-center gap-3">
        {pick?.icon
          ? <AppIconFrame><HugeiconsIcon icon={pick.icon} strokeWidth={1.75} className="size-5.5" /></AppIconFrame>
          : <AppIcon connectorId={pick?.id ?? app?.id ?? serverLogoId(draft.url)} name={shownName} />}
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <Input
            aria-label={t("settings.apiKeys.columnName")}
            value={name}
            disabled={busy || draft.exists}
            onChange={(event) => setName(event.target.value)}
            className="h-9 text-sm font-medium"
          />
          {pick && <p className="px-1 text-xs text-muted-foreground">{pick.description}</p>}
        </div>
      </div>
      {busy ? (
        <ConnectSteps
          current={step}
          steps={[
            t(draft.local ? "settings.connectors.stepStart" : "settings.connectors.stepReach", { name: draft.local ? shownName : draft.program }),
            t("settings.connectors.stepAdd"),
            t("settings.connectors.stepTools"),
          ]}
          hint={step === 0 && draft.package ? t("settings.connectors.firstTime") : undefined}
        />
      ) : (
        <>
          <ul className="flex flex-col gap-1.5" data-draft-facts="">
            <Fact icon={draft.local ? LaptopIcon : Globe02Icon}>
              {draft.local ? t("settings.connectors.runsLocal") : t("settings.connectors.connectsTo", { host: draft.program })}
            </Fact>
            {draft.package && (
              <Fact icon={Download04Icon}>
                {t("settings.connectors.downloads", { registry: draft.registry ?? "" })}{" "}
                <span className="font-medium text-foreground" data-draft-package="">{draft.package}</span>
              </Fact>
            )}
            <Fact icon={SecurityCheckIcon}>{t("settings.connectors.permission")}: {t("settings.connectors.askChanges")}</Fact>
          </ul>
          {(draft.local || suggested) && (
            <code className="max-h-32 overflow-auto rounded-lg bg-muted px-3 py-2 text-xs break-all whitespace-pre-wrap" data-suggested-config="">
              {suggested ? suggestedConfig(draft) : draft.url}
            </code>
          )}
          {app && (
            <div className="flex items-center gap-3 rounded-xl bg-primary/10 px-3 py-2.5 text-sm" data-listed-app={app.id}>
              <span className="min-w-0 flex-1">{t("settings.connectors.inApps", { name: app.name })}</span>
              <Button type="button" size="sm" variant="outline" onClick={app.open}>{t("settings.connectors.signIn")}</Button>
            </div>
          )}
        </>
      )}
      {!busy && draft.exists && <p className="text-xs text-muted-foreground">{t("settings.connectors.alreadyAdded")}</p>}
      {!busy && draft.missing.map((key, index) => (
        <FieldRow key={key} stacked id={`draft-${draft.name}-${index}`} label={key}>
          <SecretInput
            id={`draft-${draft.name}-${index}`}
            value={values[key] ?? ""}
            onChange={(value) => setValues((current) => ({ ...current, [key]: value }))}
          />
        </FieldRow>
      ))}
      {!busy && wants === "token" && (
        <FieldRow stacked id="draft-token" label={t("settings.connectors.token")} description={t("settings.connectors.tokenNeeded")}>
          <SecretInput id="draft-token" token value={token} onChange={setToken} />
        </FieldRow>
      )}
      {!busy && draft.needs_secret && (
        <FieldRow stacked id="draft-secret" label={t("settings.connectors.secret")}>
          <SecretInput id="draft-secret" value={secret} onChange={setSecret} />
        </FieldRow>
      )}
      {!busy && wants === "sign-in" && <p className="text-sm text-muted-foreground">{t("settings.connectors.signInNeeded")}</p>}
      {error && (
        <>
          <ConnectorError>{error}</ConnectorError>
          <p className="text-xs text-muted-foreground">{t("settings.connectors.nothingAdded")}</p>
        </>
      )}
      <div className="flex justify-end gap-2">
        <Button
          type="button" size="sm" variant="ghost" disabled={step === 1}
          onClick={() => {
            if (!busy) return onDismiss();
            run.current += 1;
            setStep(null);
          }}
        >
          {t("common.cancel")}
        </Button>
        {!busy && failed && (
          <Button type="button" size="sm" variant="outline" onClick={() => void add(true)}>
            {t("settings.connectors.addAnyway")}
          </Button>
        )}
        {!busy && (
          <Button type="submit" size="sm" variant="primary" disabled={!complete} data-add-submit="">
            {wants === "sign-in" ? t("settings.connectors.signIn")
              : failed ? t("desktopStartup.retry")
                : draft.exists ? t("settings.connectors.replaceKey")
                  : t(draft.turned_off ? "settings.connectors.add" : "settings.connectors.connect")}
          </Button>
        )}
      </div>
    </form>
  );
}

function ServerReady({ server, checked, pick, onTry, onSettings }: {
  server: McpServerConfig;
  checked: Promise<boolean | void>;
  pick: ServerPick | null;
  onTry: (prompt: string) => void;
  onSettings: () => void;
}) {
  const t = useT();
  const [tools, setTools] = useState<McpServerToolInfo[] | null>(null);
  const openSettings = useRef(onSettings);
  useEffect(() => { openSettings.current = onSettings; });
  useEffect(() => {
    let stopped = false;
    void checked.then(async (ok) => {
      const found = ok === false ? null : await listMcpServerTools(server.id).catch(() => []);
      if (stopped) return;
      // Settings shows what went wrong and a way to retry.
      if (found) setTools(found);
      else openSettings.current();
    });
    return () => { stopped = true; };
  }, [checked, server.id]);
  if (!tools) {
    const steps = [
      t(isLocalServer(server) ? "settings.connectors.stepStart" : "settings.connectors.stepReach", { name: server.display_name }),
      t("settings.connectors.stepAdd"),
      t("settings.connectors.stepTools"),
    ];
    return <div className={CARD}><ConnectSteps steps={steps} current={2} /></div>;
  }
  return (
    <ReadyPanel
      icon={pick?.icon
        ? <AppIconFrame><HugeiconsIcon icon={pick.icon} strokeWidth={1.75} className="size-5.5" /></AppIconFrame>
        : <AppIcon connectorId={pick?.id ?? serverLogoId(server.url, server.connector_id)} name={server.display_name} serverId={server.id} />}
      name={server.display_name}
      detail={tools.length === 0 ? t("settings.connectors.connected") : t(tools.length === 1 ? "settings.connectors.toolOne" : "settings.connectors.toolMany", { count: tools.length })}
      chips={tools.map((tool) => tool.title || tool.name.replace(/[_-]+/g, " "))}
      prompts={pick?.prompts.length ? pick.prompts : [t("settings.connectors.whatCan", { name: server.display_name })]}
      onTry={onTry}
      secondary={{ label: t("shell.navigation.settings"), run: onSettings }}
    />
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
export type AddBoxStage = "start" | "review" | "ready";

const REPOSITORY = "https://github.com/owner/repo";

interface ServerLists {
  tiles: readonly GalleryTile[];
  found: ReactNode;
  addedUrls: ReadonlySet<string>;
  apps: Omit<ComponentProps<typeof ConnectorGallery>, "query" | "hasSavedResults">;
}

function ServerStart({ query, lists, onPick }: { query: string; lists: ServerLists; onPick: (pick: ServerPick) => void }) {
  const t = useT();
  const tiles: GalleryTile[] = [
    ...SERVER_PICKS.filter((pick) => !("url" in pick.spec && lists.addedUrls.has(normalizeMcpUrl(pick.spec.url)))).map((pick) => ({
      id: pick.id, label: pick.name, description: pick.description,
      icon: pick.icon && <AppIconFrame><HugeiconsIcon icon={pick.icon} strokeWidth={1.75} className="size-5.5" /></AppIconFrame>,
      onClick: () => onPick(pick),
    })),
    ...lists.tiles,
  ].filter((tile) => matchesWords(query, tile.label, tile.description));
  return (
    <div className="@container flex min-w-0 flex-col gap-3 px-3" data-server-start="">
      {!query && lists.found}
      {tiles.length > 0 && <TileSection title={t(query ? "settings.connectors.servers" : "settings.connectors.popular")} tiles={tiles} />}
      {query && <ConnectorGallery {...lists.apps} query={query} hasSavedResults={tiles.length > 0} />}
    </div>
  );
}

export function AddBox({ mode, pick: firstPick, lists, onAdded, onSignIn, onSkillsAdded, onByHand, onSettings, onStage }: {
  mode: AddBoxMode;
  pick?: ServerPick | null;
  lists: ServerLists;
  onAdded: (server: McpServerConfig, toolCount: number | null, last: boolean) => Promise<boolean | void>;
  onSignIn: (draft: McpPasteServer) => void;
  onSkillsAdded: (skills: SkillRecord[]) => void;
  onByHand: () => void;
  onSettings: (server: McpServerConfig) => void;
  onStage: (stage: AddBoxStage) => void;
}) {
  const t = useT();
  const tryInChat = useTryInChat();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [found, setFound] = useState<Found | null>(null);
  const [handled, setHandled] = useState<ReadonlySet<number>>(new Set());
  const left = useRef(0);
  const [pick, setPick] = useState<ServerPick | null>(firstPick ?? null);
  const [folder, setFolder] = useState("");
  const [ready, setReady] = useState<{ server: McpServerConfig; checked: Promise<boolean | void> } | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const attempt = useRef(0);
  const query = mode === "server" && isSearch(text) ? text.trim() : "";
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
      else {
        left.current = next.kind === "apps" ? next.drafts.length : 0;
        setHandled(new Set());
        setFound(next);
      }
    } catch (cause) {
      if (attempt.current === mine) setError(errorText(cause));
    } finally {
      if (attempt.current === mine) setBusy(false);
    }
  }

  const readSkills = (source: SkillImportSource) =>
    read(async () => ({ kind: "skills", source, skills: await previewSkills(source) }));
  // Not `asked`: a paste alone must not connect or save.
  const readApps = (config: string, asked = true) =>
    read(async () => {
      const { servers, errors } = await parseMcpPaste(config);
      return { kind: "apps", drafts: servers, errors, asked };
    });

  function submit(typed = text, asked = true, command = false) {
    const pasted = typed.trim();
    if (!pasted || busy || (mode === "server" && !command && isSearch(pasted))) return;
    const kind = looksLikeSkill(pasted) || (mode === "github" && "link");
    if (kind === "link") void readSkills(githubLink(pasted));
    else if (kind === "file") void readSkills(new File([pasted], "SKILL.md", { type: "text/markdown" }));
    else void readApps(pasted, asked);
  }

  function choose(next: ServerPick) {
    setPick(next);
    setError(null);
    if (!needsFolder(next)) void readApps(pickConfig(next));
  }

  const askingFolder = Boolean(pick && needsFolder(pick) && !found);
  const stage = ready ? "ready" : found || askingFolder ? "review" : "start";
  useEffect(() => onStage(stage), [onStage, stage]);

  const opened = useRef(false);
  useEffect(() => {
    if (opened.current || !firstPick) return;
    opened.current = true;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- once, for the server the dialog opened on
    choose(firstPick);
  });

  async function open(picked: File | undefined) {
    if (!picked || busy) return;
    if (/\.(json|jsonc|toml)$/i.test(picked.name)) void readApps(await picked.text());
    else void readSkills(picked);
  }

  /** Counted outside state: two cards can finish at once. */
  function finish(index: number): boolean {
    left.current -= 1;
    setHandled((current) => new Set(current).add(index));
    return left.current === 0;
  }

  function clear() {
    attempt.current += 1;
    setBusy(false);
    setFound(null);
    setError(null);
    setText("");
    setPick(null);
    setFolder("");
  }

  const { ref: dropRef, dragging, dragHandlers } = useNativeFileDrop({
    accept: FILE_TYPES,
    multiple: false,
    disabled: busy,
    onFiles: ([picked]) => void open(picked),
  });

  if (ready) {
    return <ServerReady {...ready} pick={pick} onTry={(prompt) => tryInChat(prompt, ready.server.id)} onSettings={() => onSettings(ready.server)} />;
  }

  return (
    <section
      className={cn("flex min-w-0 flex-col gap-4 rounded-2xl transition-shadow", dragging && "ring-2 ring-ring ring-offset-8 ring-offset-background")}
      data-add-box={mode}
      ref={dropRef}
      {...dragHandlers}
    >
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
      {found ? null : askingFolder && pick ? (
        <form
          className={CARD}
          onSubmit={(event) => {
            event.preventDefault();
            if (folder.trim() && !busy) void readApps(pickConfig(pick, folder));
          }}
        >
          <div className="flex items-center gap-3">
            {pick.icon && <AppIconFrame><HugeiconsIcon icon={pick.icon} strokeWidth={1.75} className="size-5.5" /></AppIconFrame>}
            <div className="flex min-w-0 flex-col">
              <span className="text-sm font-medium">{pick.name}</span>
              <span className="text-xs text-muted-foreground">{pick.description}</span>
            </div>
          </div>
          <FieldRow stacked id="pick-folder" label={t("settings.connectors.folderAsk")}>
            <Input id="pick-folder" autoFocus={true} spellCheck={false} value={folder} placeholder="/Users/you/Documents" onChange={(event) => setFolder(event.target.value)} />
          </FieldRow>
          <div className="flex justify-end gap-2">
            <Button type="button" size="sm" variant="ghost" onClick={clear}>{t("common.cancel")}</Button>
            <Button type="submit" size="sm" variant="primary" disabled={busy || !folder.trim()}>{t("settings.connectors.next")}</Button>
          </div>
        </form>
      ) : mode === "file" ? (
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
            rows={1}
            spellCheck={false}
            aria-label={t(mode === "server" ? "settings.connectors.pasteLabel" : "settings.connectors.importGithub")}
            placeholder={mode === "server" ? t("settings.connectors.searchOrPaste") : REPOSITORY}
            onChange={(event) => {
              setText(event.target.value);
              setError(null);
            }}
            onPaste={(event) => {
              const pasted = event.clipboardData.getData("text");
              if (text.trim() || !pasted.trim()) return;
              event.preventDefault();
              setText(pasted);
              submit(pasted, false);
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                submit();
              }
            }}
            className="max-h-60 min-h-11 resize-none rounded-2xl px-4 py-2.5 text-sm"
          />
          {text.trim() && (
            // A search can also be a command: Enter only searches, this button connects to it.
            <Button
              type="button" variant={query ? "outline" : "primary"} className="self-end" disabled={busy}
              onClick={() => submit(text, true, true)} data-add-read=""
            >
              {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
              {t("settings.connectors.next")}
            </Button>
          )}
        </form>
      )}
      {error && <ConnectorError><span className="whitespace-pre-line">{error}</span></ConnectorError>}
      {mode === "server" && !found && !askingFolder && (!text.trim() || query) && (
        <>
          <div className="-mx-3 h-[min(30rem,52dvh)] overflow-y-auto">
            <ServerStart query={query} lists={lists} onPick={choose} />
          </div>
          <div className="flex flex-wrap items-center gap-x-1 gap-y-2 border-t border-border/60 pt-3">
            <Button type="button" variant="ghost" size="sm" className="-ms-2 text-muted-foreground" onClick={() => file.current?.click()}>
              <HugeiconsIcon icon={Upload01Icon} data-icon="inline-start" />
              {t("settings.connectors.dropConfig")}
            </Button>
            <Button type="button" variant="ghost" size="sm" className="text-muted-foreground" onClick={onByHand} data-add-by-hand="">
              {t("settings.connectors.byHand")}
            </Button>
          </div>
        </>
      )}
      {found?.kind === "apps" && (
        <>
          {found.drafts.map((draft, index) => {
            if (handled.has(index)) return null;
            const app = pick ? null : listedApp(draft, lists.apps.catalog.filter((entry) => !lists.apps.addedIds.has(entry.id)));
            return (
              <DraftCard
                key={index}
                draft={draft}
                only={found.asked && found.drafts.length === 1}
                pick={pick}
                app={app && { name: app.name, id: app.id, open: () => lists.apps.onPick(app) }}
                onAdded={(server, toolCount) => {
                  const last = finish(index);
                  const checked = onAdded(server, toolCount, last);
                  if (last && server.is_enabled && toolCount !== null) setReady({ server, checked });
                }}
                onSignIn={(asked) => {
                  clear();
                  onSignIn(asked);
                }}
                onDismiss={() => {
                  if (finish(index)) clear();
                }}
              />
            );
          })}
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
