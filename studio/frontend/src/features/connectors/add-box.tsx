// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { FlowActions, FlowHead, FlowHero, FlowStep, focusesFields } from "@/components/flow-dialog";
import { useNativeFileDrop } from "@/features/native-intents";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { listMcpServerTools, type McpServerConfig, type McpServerToolInfo } from "@/features/chat";
import { type McpPasteServer, parseMcpPaste } from "@/features/chat/api/mcp-servers-api";
import { ReadyPanel, useTryInChat } from "@/features/chat/components/ready-panel";
import {
  type SkillImportSource,
  type SkillPreview,
  type SkillRecord,
  importSkills,
  previewSkills,
} from "@/features/chat/api/skills-api";
import { openExternalLink } from "@/lib/open-link";
import { cn } from "@/lib/utils";
import { ArrowUpRight01Icon, CodeIcon, Search01Icon, Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, type ReactNode, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { githubLink, githubProject, isSearch, listedApp, looksLikeSkill } from "./add-box-model";
import { type Added, errorText } from "./connect-draft";
import { ConnectSteps } from "./connect-steps";
import { ConnectorGallery, type GalleryTile, OwnCard, TileSection } from "./connector-gallery";
import { AppIcon, ConnectorError, serverLogoId } from "./connector-layout";
import { isLocalServer, searchable } from "./connector-model";
import { Command, DraftCard } from "./draft-card";
import { DraftList } from "./draft-list";
import { OwnServer } from "./own-server";
import { UNSLOTH_TEXT, alsoCalled, tellingWords, wordMatcher } from "./search-words";
import { type ServerPick, pickConfig, firstPrompts, ownServerFile, pickForProject, pickForUrl } from "./server-picks";

type Found =
  | { kind: "apps"; text: string; drafts: McpPasteServer[]; errors: string[]; project?: string }
  | { kind: "skills"; source: SkillImportSource; skills: SkillPreview[] };

const FILE_TYPES = ".json,.jsonc,.toml,.zip,.skill,.md";

function ServerReady({ server, checked, pick, onTry, onDone, onSettings }: {
  server: McpServerConfig;
  checked: Promise<boolean | void>;
  pick: ServerPick | null;
  onTry: (prompt: string) => void;
  onDone: () => void;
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
      if (found) setTools(found);
      else openSettings.current();
    });
    return () => { stopped = true; };
  }, [checked, server.id]);
  const known = pickForUrl(server.url);
  const icon = <AppIcon large={true} connectorId={pick?.id ?? serverLogoId(server.url, server.connector_id)} name={server.display_name} serverId={server.id} />;
  if (!tools) {
    const title = t("settings.connectors.connectNamed", { name: server.display_name });
    return (
      <FlowStep>
        <FlowHead quiet={true} title={title} />
        <FlowHero icon={icon} title={title} detail={pick?.description} />
        <ConnectSteps
          current={2}
          steps={[
            t(isLocalServer(server) ? "settings.connectors.stepStart" : "settings.connectors.stepReach", { name: server.display_name }),
            t("settings.connectors.stepAdd"),
            t("settings.connectors.stepTools"),
          ]}
        />
      </FlowStep>
    );
  }
  const prompts = known ? firstPrompts(known, server.url) : [];
  const file = ownServerFile(server.url);
  return (
    <ReadyPanel
      icon={icon}
      name={server.display_name}
      detail={tools.length === 0 ? t("settings.connectors.connected") : t(tools.length === 1 ? "settings.connectors.toolOne" : "settings.connectors.toolMany", { count: tools.length })}
      chips={tools.map((tool) => tool.title || tool.name.replace(/[_-]+/g, " "))}
      prompts={prompts.length ? prompts.map(({ shown }) => shown) : [t("settings.connectors.whatCan", { name: server.display_name })]}
      note={file && (
        <section className="flex min-w-0 flex-col gap-1 text-sm" data-own-file="">
          <p className="text-pretty text-muted-foreground">{t("settings.connectors.ownEdit", { check: t("settings.connectors.check") })}</p>
          <Command>{file}</Command>
        </section>
      )}
      onTry={(shown) => onTry(prompts.find((prompt) => prompt.shown === shown)?.sent ?? shown)}
      onDone={onDone}
      secondary={{ label: t("shell.navigation.settings"), run: onSettings }}
    />
  );
}

function SkillPicker({ source, skills, onAdded, onBack }: {
  source: SkillImportSource;
  skills: SkillPreview[];
  onAdded: (skills: SkillRecord[]) => void;
  onBack: () => void;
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
      if (imported.length > 1 || (imported.length && failed.length)) {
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
    <div className="flex min-w-0 flex-col gap-3" data-add-skills="">
      <FlowHead title={t("skills.pick")} description={t("settings.connectors.aboutSkills")} onBack={busy ? undefined : onBack} />
      <ul className="-mx-2 flex flex-col gap-1">
        {skills.map((skill) => (
          <li key={skill.name}>
            <label className={cn("flex items-start gap-3 rounded-xl px-3 py-2.5", skill.error ? "opacity-70" : "cursor-pointer hover:bg-muted/50")}>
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
                <span className={cn("line-clamp-2 text-sm", skill.error ? "text-destructive" : "text-muted-foreground")}>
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
      <FlowActions>
        <Button type="button" variant="primary" disabled={busy || picked.size === 0} onClick={() => void add()} data-add-submit="">
          {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
          {picked.size === 0 ? t("settings.connectors.add") : t(replaces ? "settings.connectors.addOrReplace" : "settings.connectors.addCount", { count: picked.size })}
        </Button>
      </FlowActions>
    </div>
  );
}

export type AddBoxMode = "server" | "github" | "file";

const REPOSITORY = "https://github.com/owner/repo";
const MORE_SERVERS = "https://github.com/mcp";

const SKILL_REPOSITORIES = [
  { id: "anthropics/skills", label: "Anthropic's skills", description: "Documents, slides, spreadsheets, design and more." },
];

export interface ServerGroup {
  title: string;
  tiles: GalleryTile[];
}

interface ServerLists {
  groups: (onPick: (pick: ServerPick) => void) => ServerGroup[];
  found: ReactNode;
  apps: Omit<ComponentProps<typeof ConnectorGallery>, "query" | "hasSavedResults">;
}

function ServerStart({ query, lists, onPick, onOwn, onCommand }: {
  query: string;
  lists: ServerLists;
  onPick: (pick: ServerPick) => void;
  onOwn: () => void;
  onCommand: () => void;
}) {
  const t = useT();
  const groups = lists.groups(onPick);
  const findMore = (leads = false) => (
    <Button
      type="button" variant={leads ? "outline" : "ghost"} size="sm" className={leads ? "mt-2" : "self-center text-muted-foreground"} data-find-more=""
      onClick={() => openExternalLink(query ? `${MORE_SERVERS}?${new URLSearchParams({ q: tellingWords(query).join(" ") })}` : MORE_SERVERS)}
    >
      {t("settings.connectors.findMore")}
      <HugeiconsIcon icon={ArrowUpRight01Icon} data-icon="inline-end" />
    </Button>
  );
  if (!query) {
    return (
      <div className="@container flex min-w-0 flex-col gap-6" data-server-start="">
        <OwnCard icon={CodeIcon} title={t("settings.connectors.ownServer")} hint={t("settings.connectors.ownServerHint")} onClick={onOwn} data-own-card="" />
        {lists.found}
        {groups.map((group) => <TileSection key={group.title} quiet={true} {...group} />)}
        {findMore()}
      </div>
    );
  }
  const all = groups.flatMap((group) => group.tiles);
  const textOf = (tile: GalleryTile) => `${tile.label} ${tile.description} ${alsoCalled(tile.id)}`.toLowerCase();
  const { matches, loose } = wordMatcher(query, [...all.map(textOf), ...lists.apps.catalog.map(searchable), UNSLOTH_TEXT]);
  const tiles = all.filter((tile) => matches(textOf(tile)));
  const asCommand = /^\S+(\s\S+)?$/.test(query) && (
    <Button type="button" variant="ghost" size="sm" className="max-w-full self-center text-muted-foreground" onClick={onCommand} data-add-command="">
      <span className="truncate">{t("settings.connectors.asCommand", { text: query })}</span>
    </Button>
  );
  const none = tiles.length === 0 && ![...lists.apps.catalog.map(searchable), UNSLOTH_TEXT].some(matches);
  return (
    <div className="@container flex min-w-0 flex-col gap-4" data-server-start="">
      {tiles.length > 0 && <TileSection quiet={true} title={t("settings.connectors.servers")} tiles={tiles} />}
      <ConnectorGallery
        {...lists.apps}
        quiet={true}
        query={query}
        matches={matches}
        hasSavedResults={tiles.length > 0}
        empty={
          <div role="status" className="flex flex-col items-center gap-1.5 px-4 pt-14 text-center" data-server-none="">
            <p className="text-sm font-medium">{t("settings.connectors.noMatch", { query })}</p>
            <p className="max-w-sm text-sm text-pretty text-muted-foreground">{t("settings.connectors.noMatchHint")}</p>
            {findMore(true)}
            {asCommand}
          </div>
        }
      />
      {!none && findMore()}
      {!none && loose && asCommand}
    </div>
  );
}

export function AddBox({ mode, pick: firstPick, own: startsOwn = false, lists, onAdded, onSignIn, onSkillsAdded, onByHand, onSettings, onBack, onClose }: {
  mode: AddBoxMode;
  pick?: ServerPick | null;
  own?: boolean;
  lists: ServerLists;
  onAdded: (added: Added) => Promise<boolean | void>;
  onSignIn: (draft: McpPasteServer) => void;
  onSkillsAdded: (skills: SkillRecord[]) => void;
  onByHand: () => void;
  onSettings: (server: McpServerConfig) => void;
  onBack?: () => void;
  onClose: () => void;
}) {
  const t = useT();
  const tryInChat = useTryInChat();
  const [text, setText] = useState("");
  const [own, setOwn] = useState(startsOwn);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [found, setFound] = useState<Found | null>(null);
  const [done, setDone] = useState<ReadonlySet<number>>(new Set());
  const [open, setOpen] = useState<number | null>(null);
  const [pick, setPick] = useState<ServerPick | null>(firstPick ?? null);
  const [ready, setReady] = useState<{ server: McpServerConfig; checked: Promise<boolean | void> } | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const attempt = useRef(0);
  const query = mode === "server" && isSearch(text) ? text.trim() : "";

  async function read(task: () => Promise<Found>) {
    const mine = ++attempt.current;
    setBusy(true);
    setError(null);
    try {
      const next = await task();
      if (attempt.current !== mine) return;
      const nothing = next.kind === "apps" ? !next.drafts.length : !next.skills.length;
      if (nothing) {
        setPick(null);
        setError(next.kind === "apps" ? next.errors.join("\n") || t("settings.connectors.nothingFound") : t("settings.connectors.noSkillsThere"));
      } else {
        setDone(new Set());
        setOpen(next.kind === "apps" && next.drafts.length === 1 ? 0 : null);
        setFound(next);
      }
    } catch (cause) {
      if (attempt.current !== mine) return;
      setPick(null);
      setError(errorText(cause));
    } finally {
      if (attempt.current === mine) setBusy(false);
    }
  }

  const readSkills = (source: SkillImportSource) =>
    read(async () => ({ kind: "skills", source, skills: await previewSkills(source) }));
  // Reading only fills the review: nothing connects or saves until its own button is pressed.
  const readApps = (config: string) =>
    read(async () => {
      const { servers, errors } = await parseMcpPaste(config);
      return { kind: "apps", text: config, drafts: servers, errors };
    });
  const readProject = (link: string) =>
    read(async () => {
      const { servers, errors, text: setup } = await parseMcpPaste(link);
      if (servers.length && setup) {
        return { kind: "apps", text: setup, drafts: servers, errors, project: githubProject(link).split("/").slice(0, 2).join("/") };
      }
      const skills = await previewSkills(link).catch(() => []);
      return skills.length ? { kind: "skills", source: link, skills } : { kind: "apps", text: link, drafts: [], errors };
    });

  function submit(typed = text, command = false) {
    const pasted = typed.trim();
    if (!pasted || busy || (mode === "server" && !command && isSearch(pasted))) return;
    const kind = looksLikeSkill(pasted) || (mode === "github" && "link");
    const listed = kind === "link" && mode === "server" ? pickForProject(githubProject(pasted)) : undefined;
    if (listed) choose(listed);
    else if (kind === "link") void (mode === "server" ? readProject : readSkills)(githubLink(pasted));
    else if (kind === "file") void readSkills(new File([pasted], "SKILL.md", { type: "text/markdown" }));
    else void readApps(pasted);
  }

  function choose(next: ServerPick) {
    setPick(next);
    void readApps(pickConfig(next));
  }

  const opened = useRef(false);
  useEffect(() => {
    if (opened.current || !firstPick) return;
    opened.current = true;
    choose(firstPick);
  });

  async function openFile(picked: File | undefined) {
    if (!picked || busy) return;
    if (/\.(json|jsonc|toml)$/i.test(picked.name)) void readApps(await picked.text());
    else void readSkills(picked);
  }

  function restart() {
    attempt.current += 1;
    setBusy(false);
    setFound(null);
    setOpen(null);
    setError(null);
    setPick(null);
  }

  const { ref: dropRef, dragging, dragHandlers } = useNativeFileDrop({
    accept: FILE_TYPES,
    multiple: false,
    disabled: busy,
    onFiles: ([picked]) => void openFile(picked),
  });

  const drafts = found?.kind === "apps" ? found.drafts : [];
  const several = drafts.length > 1;
  const draft = open === null ? undefined : drafts[open];

  if (ready) {
    const finish = () => {
      setReady(null);
      setOpen(null);
      if (!several) onClose();
    };
    return (
      <ServerReady
        key={ready.server.id}
        {...ready}
        pick={pick}
        onTry={(prompt) => tryInChat(prompt, ready.server.id)}
        onDone={finish}
        onSettings={() => onSettings(ready.server)}
      />
    );
  }

  if (draft && found?.kind === "apps") {
    const app = pick ? null : listedApp(draft, lists.apps.catalog.filter((entry) => !lists.apps.addedIds.has(entry.id)));
    return (
      <DraftCard
        key={`${open}:${draft.cannot_start ?? ""}`}
        draft={draft}
        pick={pick}
        app={app && { name: app.name, id: app.id, open: () => lists.apps.onPick(app) }}
        project={found.project}
        skipped={several ? [] : found.errors}
        onFill={async (values) => {
          // A project's own text must not be filled in from this computer's variables.
          const { servers, errors } = await parseMcpPaste(found.text, Boolean(found.project), values);
          const filled = servers[open ?? 0];
          if (!filled) throw new Error(errors.join("\n") || t("settings.connectors.nothingFound"));
          return filled;
        }}
        onRecheck={() => void read(async () => {
          const { servers, errors } = await parseMcpPaste(found.text, Boolean(found.project));
          return { ...found, drafts: servers, errors };
        })}
        onAdded={(added) => {
          const checked = onAdded(added);
          if (open !== null) setDone((current) => new Set(current).add(open));
          if (added.server.is_enabled && added.toolCount !== null) setReady({ server: added.server, checked });
          else if (several) setOpen(null);
          else if (added.server.is_enabled) onSettings(added.server);
          else onClose();
        }}
        onSignIn={onSignIn}
        onDismiss={() => {
          if (several) setOpen(null);
          else if (firstPick && pick) onClose();
          else restart();
        }}
      />
    );
  }

  if (several && found?.kind === "apps") {
    return (
      <DraftList
        drafts={drafts}
        errors={found.errors}
        done={done}
        onOpen={setOpen}
        onAdded={(index, added) => {
          void onAdded(added);
          setDone((current) => new Set(current).add(index));
        }}
        onBack={restart}
        onClose={onClose}
      />
    );
  }

  if (found?.kind === "skills") {
    return <SkillPicker source={found.source} skills={found.skills} onBack={restart} onAdded={onSkillsAdded} />;
  }

  if (pick && !error) {
    return (
      <FlowStep className="items-center">
        <FlowHead quiet={true} title={t("settings.connectors.connectNamed", { name: pick.name })} />
        <Spinner className="size-5" />
      </FlowStep>
    );
  }

  if (own) {
    return (
      <OwnServer
        busy={busy} error={error} onRead={(config) => submit(config, true)} onByHand={onByHand}
        onBack={() => {
          restart();
          setOwn(false);
        }}
      />
    );
  }

  const typed = text.trim();
  return (
    <section
      className={cn("flex min-w-0 flex-1 flex-col gap-5 rounded-2xl transition-shadow", dragging && "ring-2 ring-ring ring-offset-8 ring-offset-background")}
      data-add-box={mode}
      ref={dropRef}
      {...dragHandlers}
    >
      <FlowHead
        title={t(mode === "server" ? "settings.connectors.custom" : mode === "github" ? "settings.connectors.importGithub" : "settings.connectors.importFile")}
        description={t(mode === "server" ? "settings.connectors.aboutServers" : mode === "github" ? "settings.connectors.githubHint" : "settings.connectors.fileHint")}
        onBack={onBack}
      />
      <input
        ref={file}
        type="file"
        accept={FILE_TYPES}
        className="hidden"
        onChange={(event) => {
          const picked = event.target.files?.[0];
          event.target.value = "";
          void openFile(picked);
        }}
      />
      {mode === "file" ? (
        <button
          type="button"
          disabled={busy}
          onClick={() => file.current?.click()}
          className={cn(
            "flex min-h-56 flex-1 flex-col items-center justify-center gap-3 rounded-2xl border border-dashed border-border px-6 text-center transition-colors hover:bg-muted/50 focus-visible:border-ring focus-visible:outline-none",
            dragging && "border-ring bg-muted/50",
          )}
        >
          {busy ? <Spinner className="size-6" /> : <HugeiconsIcon icon={Upload01Icon} className="size-6 text-muted-foreground" />}
          <span className="text-sm font-medium">{t("settings.connectors.dropFile")}</span>
        </button>
      ) : (
        <form
          id="add-box-form"
          className="sticky -top-4 z-10 -mt-4 bg-background pt-4 pb-1"
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
        >
          <div className="relative">
            <HugeiconsIcon icon={Search01Icon} aria-hidden={true} className="pointer-events-none absolute start-4 top-3.5 size-4 text-muted-foreground" />
            <Textarea
              autoFocus={focusesFields()}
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
                submit(pasted);
              }}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  submit();
                }
              }}
              className="max-h-60 min-h-11 resize-none rounded-3xl ps-10.5 pe-4 py-2.5 text-sm"
            />
          </div>
        </form>
      )}
      {error && <ConnectorError><span className="whitespace-pre-line">{error}</span></ConnectorError>}
      {mode === "server" && !typed || query ? (
        <ServerStart query={query} lists={lists} onPick={choose} onOwn={() => setOwn(true)} onCommand={() => submit(text, true)} />
      ) : typed && !error && mode === "server" ? (
        <p className="text-sm text-muted-foreground">{t("settings.connectors.readHint")}</p>
      ) : !typed && mode === "github" ? (
        <TileSection
          quiet={true}
          title={t("settings.connectors.popular")}
          tiles={SKILL_REPOSITORIES.map((repository) => ({
            ...repository,
            icon: <AppIcon connectorId="github" name="GitHub" />,
            onClick: () => {
              setText(githubLink(repository.id));
              submit(repository.id);
            },
          }))}
        />
      ) : null}
      {mode === "server" && (!typed || query) ? (
        <FlowActions
          start={(
            <div className="-ms-2 flex flex-wrap items-center gap-1">
              <Button type="button" variant="ghost" size="sm" className="text-muted-foreground" onClick={() => file.current?.click()}>
                <HugeiconsIcon icon={Upload01Icon} data-icon="inline-start" />
                {t("settings.connectors.dropConfig")}
              </Button>
            </div>
          )}
        />
      ) : mode === "file" ? null : (
        <FlowActions>
          <Button type="submit" form="add-box-form" variant="primary" disabled={busy || !typed} data-add-read="">
            {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
            {t("settings.connectors.next")}
          </Button>
        </FlowActions>
      )}
    </section>
  );
}
