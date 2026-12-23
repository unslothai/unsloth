// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Alert02Icon,
  PlusSignIcon,
  Search01Icon,
  Settings01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  type McpServerConfig,
  type SkillRecord,
  listMcpServers,
  setSkillEnabled,
  useMcpServersDialogStore,
  useSkillsCatalog,
} from "@/features/chat";
import {
  type ConnectorEntry,
  ConnectorLogo,
  listConnectorCatalog,
  menuConnectors,
  useConnectorsDeepLink,
} from "@/features/connectors";
import {
  SettingsSection as StudioSettingsSection,
  useSettingsDialogStore,
} from "@/features/settings";
import { type TranslationKey, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { AppSuggestions } from "../chat/claw-greeting";
import { MemoryList } from "../memory/memory-list";
import { type ClawLibraryTab, useClawStore } from "../store";
import type { ClawSettings, DeepPartial } from "../types";
import { useCardClass, useLibraryHost } from "./library-host";

type Save = (patch: DeepPartial<ClawSettings>) => Promise<boolean>;

const TABS: ClawLibraryTab[] = ["memory", "skills", "apps", "mcp"];
const USES = ["chat", "jobs", "trusted"] as const;
const SEARCH_FROM = 7;

const SOURCE_KEYS: Record<SkillRecord["source"], TranslationKey> = {
  agents: "skills.sourceAgents",
  claude: "skills.sourceClaude",
  bundled: "skills.sourceBundled",
};

function openApps(serverId?: string): void {
  if (serverId) useConnectorsDeepLink.setState({ serverId, signIn: false });
  useSettingsDialogStore.getState().openDialog("connectors");
}

function useServers() {
  const [servers, setServers] = useState<McpServerConfig[] | null>(null);
  const [catalog, setCatalog] = useState<ConnectorEntry[]>([]);
  const [failed, setFailed] = useState(false);
  const mcpOpen = useMcpServersDialogStore((state) => state.open);
  const inDialog = useLibraryHost() !== null;
  const settingsOpen = useSettingsDialogStore((state) => state.open) && !inDialog;
  useEffect(() => {
    if (mcpOpen || settingsOpen) return;
    listMcpServers().then(
      (next) => {
        setServers(next);
        setFailed(false);
      },
      () => setFailed(true),
    );
  }, [mcpOpen, settingsOpen]);
  useEffect(() => {
    listConnectorCatalog().then(setCatalog, () => setCatalog([]));
  }, []);
  const known = menuConnectors(servers ?? [], catalog).filter(
    ({ server, entry }) => entry || server.connector_id,
  );
  const appIds = new Set(known.map(({ server }) => server.id));
  return {
    failed,
    loading: servers === null && !failed,
    apps: known.map(({ server, entry, description }) => ({
      server,
      logo: entry?.id ?? server.connector_id,
      description,
    })),
    mcp: (servers ?? [])
      .filter((server) => !appIds.has(server.id))
      .map((server) => ({ server, logo: null, description: "" })),
  };
}

function Row({
  icon,
  title,
  note,
  dim,
  onOpen,
  children,
}: {
  icon?: ReactNode;
  title: string;
  note?: string;
  dim?: boolean;
  onOpen?: () => void;
  children: ReactNode;
}): ReactElement {
  const text = (
    <>
      {icon}
      <span
        className={cn(
          "flex min-w-0 flex-1 flex-col gap-0.5",
          dim && "opacity-60",
        )}
      >
        <span
          className="truncate text-sm leading-snug font-medium text-foreground"
          title={title}
        >
          {title}
        </span>
        {note ? (
          <span
            className="truncate text-xs leading-snug text-muted-foreground"
            title={note}
          >
            {note}
          </span>
        ) : null}
      </span>
    </>
  );
  return (
    <div
      className={cn(
        "flex min-w-0 items-center gap-3",
        onOpen
          ? "-mx-2.5 my-0.5 rounded-md px-2.5 py-0.5 transition-colors has-[[data-claw-library-open]:focus-visible]:ring-1 has-[[data-claw-library-open]:focus-visible]:ring-ring has-[[data-claw-library-open]:hover]:bg-muted dark:has-[[data-claw-library-open]:hover]:bg-muted/70"
          : "py-1",
      )}
    >
      {onOpen ? (
        <button
          type="button"
          onClick={onOpen}
          className="flex min-w-0 flex-1 cursor-pointer items-center gap-3 py-1.5 text-left focus-visible:outline-none"
          data-claw-library-open=""
        >
          {text}
        </button>
      ) : (
        <div className="flex min-w-0 flex-1 items-center gap-3 py-1.5">
          {text}
        </div>
      )}
      {children}
    </div>
  );
}

function Note({ children }: { children: ReactNode }): ReactElement {
  return <p className="py-3 text-sm text-muted-foreground">{children}</p>;
}

function ServerRow({
  server,
  logo,
  description,
  settings,
  save,
  onManage,
}: {
  server: McpServerConfig;
  logo?: string | null;
  description: string;
  settings: ClawSettings;
  save: Save;
  onManage: () => void;
}): ReactElement {
  const t = useT();
  const [open, setOpen] = useState(false);
  const uses = USES.filter((use) => settings.mcp[use].includes(server.id));
  const on = uses.includes("chat") || uses.includes("jobs");
  const change = (wanted: Partial<Record<(typeof USES)[number], boolean>>) => {
    const mcp: Partial<Record<(typeof USES)[number], string[]>> = {};
    for (const use of USES) {
      if (wanted[use] === undefined) continue;
      const rest = settings.mcp[use].filter((id) => id !== server.id);
      mcp[use] = wanted[use] ? [...rest, server.id] : rest;
    }
    void save({ mcp });
  };
  const note = !server.is_enabled
    ? t("claw.settings.mcp.disabled")
    : on
      ? uses.map((use) => t(`claw.settings.mcp.${use}`)).join(" · ")
      : description;
  return (
    <div data-claw-server={server.id}>
      <Row
        icon={
          <ConnectorLogo
            connectorId={logo}
            name={server.display_name}
            serverId={server.id}
          />
        }
        title={server.display_name}
        note={note}
        dim={!server.is_enabled}
        onOpen={onManage}
      >
        <Popover open={open} onOpenChange={setOpen}>
          <PopoverTrigger asChild={true}>
            <Button
              variant="ghost"
              size="icon"
              className="size-6 shrink-0 p-1 text-muted-foreground hover:text-foreground"
              aria-label={`${server.display_name}: ${t("claw.settings.studio.manage")}`}
              title={t("claw.settings.studio.manage")}
            >
              <HugeiconsIcon
                icon={Settings01Icon}
                strokeWidth={1.75}
                className="size-4"
              />
            </Button>
          </PopoverTrigger>
          <PopoverContent align="end" className="flex w-64 flex-col gap-3 rounded-2xl p-4">
            {USES.map((use) => (
              <label
                key={use}
                className="flex cursor-pointer items-center justify-between gap-3 text-sm"
              >
                {t(`claw.settings.mcp.${use}`)}
                <Checkbox
                  checked={uses.includes(use)}
                  onCheckedChange={(value) => change({ [use]: value === true })}
                  aria-label={`${server.display_name}: ${t(`claw.settings.mcp.${use}`)}`}
                />
              </label>
            ))}
            <p className="text-xs leading-snug text-muted-foreground">
              {t("claw.settings.mcp.columnsHint")}
            </p>
            <Button
              size="sm"
              variant="outline"
              className="rounded-full"
              onClick={() => {
                setOpen(false);
                onManage();
              }}
            >
              {t("claw.settings.studio.manage")}
            </Button>
          </PopoverContent>
        </Popover>
        <Switch
          checked={on}
          // Off also drops "Always allow", so turning it back on asks again.
          onCheckedChange={(value) =>
            change(
              value
                ? { chat: true }
                : { chat: false, jobs: false, trusted: false },
            )
          }
          aria-label={server.display_name}
        />
      </Row>
    </div>
  );
}

function SkillRow({
  skill,
  dim,
}: { skill: SkillRecord; dim: boolean }): ReactElement {
  const t = useT();
  const host = useLibraryHost();
  const [busy, setBusy] = useState(false);
  return (
    <div data-claw-skill={skill.name}>
      <Row
        title={skill.name}
        note={skill.description}
        dim={dim}
        onOpen={() => {
          const skillKey = `${skill.source}:${skill.name}`;
          if (host) host.openSkills(skillKey);
          else useClawStore.setState({ skillsOpen: true, skillKey });
        }}
      >
        <span className="shrink-0 text-xs text-muted-foreground max-sm:hidden">
          {t(SOURCE_KEYS[skill.source])}
        </span>
        <Switch
          checked={skill.enabled}
          disabled={busy || dim}
          onCheckedChange={(enabled) => {
            setBusy(true);
            setSkillEnabled(skill.name, enabled)
              .catch((error: unknown) =>
                toast.error(t("skills.updateError"), {
                  description:
                    error instanceof Error ? error.message : undefined,
                }),
              )
              .finally(() => setBusy(false));
          }}
          aria-label={t(skill.enabled ? "skills.disable" : "skills.enable", {
            name: skill.name,
          })}
        />
      </Row>
    </div>
  );
}

export function LibrarySection({
  settings,
  save,
  name,
}: {
  settings: ClawSettings;
  save: Save;
  name: string;
}): ReactElement {
  const t = useT();
  const host = useLibraryHost();
  const card = useCardClass();
  const tab = useClawStore((state) => state.libraryTab);
  const [query, setQuery] = useState("");
  const catalog = useSkillsCatalog();
  const { apps, mcp, loading, failed } = useServers();
  const skills = catalog.skills.filter(
    (skill) => skill.valid && !skill.shadowed,
  );
  const labels: Record<ClawLibraryTab, string> = {
    memory: t("claw.settings.library.memory"),
    skills: t("claw.settings.studio.skills"),
    apps: t("settings.connectors.apps"),
    mcp: "MCP",
  };
  const counts: Record<ClawLibraryTab, number> = {
    memory: 0,
    skills: skills.length,
    apps: apps.length,
    mcp: mcp.length,
  };
  // The MCP dialog belongs to the chat page; the Settings dialog has its own page for servers.
  const openMcp = () => (host ? openApps() : useMcpServersDialogStore.getState().setOpen(true));
  const add: Record<ClawLibraryTab, (() => void) | null> = {
    memory: null,
    skills: () => (host ? host.openSkills() : useClawStore.setState({ skillsOpen: true })),
    apps: () => openApps(),
    mcp: openMcp,
  };
  const has = (...words: string[]) =>
    words.some((word) =>
      word.toLowerCase().includes(query.trim().toLowerCase()),
    );
  const servers = (tab === "apps" ? apps : mcp).filter(
    ({ server, description }) => has(server.display_name, description),
  );
  const found = skills.filter((skill) => has(skill.name, skill.description));
  const searchable = counts[tab] >= SEARCH_FROM;
  let body: ReactNode;
  if (tab === "skills") {
    body = (
      <>
        <Row
          title={t("claw.settings.studio.skills")}
          note={t("claw.settings.studio.skillsHint", { name })}
        >
          <Switch
            checked={settings.skills.enabled}
            onCheckedChange={(enabled) => void save({ skills: { enabled } })}
            aria-label={t("claw.settings.studio.skills")}
          />
        </Row>
        {found.map((skill) => (
          <SkillRow
            key={`${skill.source}:${skill.name}`}
            skill={skill}
            dim={!settings.skills.enabled}
          />
        ))}
      </>
    );
  } else if (failed) {
    body = <Note>{t("claw.settings.mcp.loadFailed")}</Note>;
  } else if (loading) {
    body = <Spinner className="mx-auto my-4 size-4" />;
  } else if (counts[tab] === 0) {
    body = (
      <Note>{t("claw.settings.mcp.none")}</Note>
    );
  } else {
    body = servers.map((row) => (
      <ServerRow
        key={row.server.id}
        {...row}
        settings={settings}
        save={save}
        onManage={
          tab === "apps" || host
            ? () => openApps(row.server.id)
            : () =>
                useMcpServersDialogStore.setState({
                  open: true,
                  editId: row.server.id,
                })
        }
      />
    ));
  }
  const action = add[tab];
  return (
    <div className={host ? undefined : "border-b border-border pb-7"} data-claw-library={tab}>
      <StudioSettingsSection
        title={t("claw.settings.library.label")}
        actionAlign="center"
        action={
          <span className="flex h-8 shrink-0 items-center">
            {action ? (
              <Button
                size="sm"
                variant="outline"
                onClick={action}
                data-claw-library-add=""
              >
                <HugeiconsIcon
                  icon={PlusSignIcon}
                  strokeWidth={2}
                  className="size-4"
                />
                {t("settings.connectors.add")}
              </Button>
            ) : null}
          </span>
        }
      >
        <div className="flex flex-col gap-3">
          <Tabs
            value={tab}
            onValueChange={(value) => {
              setQuery("");
              useClawStore.setState({ libraryTab: value as ClawLibraryTab });
            }}
          >
            <TabsList
              unstyled={true}
              className={cn("w-full flex-wrap justify-start! gap-0.5 @xs:gap-1", host && "-ml-2 @xs:-ml-3")}
              aria-label={t("claw.settings.library.label")}
            >
              {TABS.map((value) => (
                <TabsTrigger
                  key={value}
                  value={value}
                  indicatorClassName="rounded-full bg-muted"
                  className="h-8 flex-none cursor-pointer px-2 text-ui-13 @xs:px-3"
                  data-claw-library-tab={value}
                >
                  {labels[value]}
                  {counts[value] > 0 ? (
                    <span className="ml-1.5 tabular-nums opacity-60">
                      {counts[value]}
                    </span>
                  ) : null}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
          {searchable ? (
            <div className="relative">
              <HugeiconsIcon
                icon={Search01Icon}
                strokeWidth={1.75}
                className="pointer-events-none absolute start-3.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
              />
              <Input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder={t("common.search")}
                aria-label={t("common.search")}
                className="ps-10"
              />
            </div>
          ) : null}
          {host || tab === "memory" ? (
            // Stays mounted in the dialog: a half-typed memory survives a look at another tab.
            <div className={tab === "memory" ? "contents" : "hidden"}>
              <MemoryList />
            </div>
          ) : null}
          {tab === "memory" || (tab === "apps" && !failed && !loading && apps.length === 0) ? null : (
            <div className={card}>
              {body}
              {tab === "mcp" ? (
                <p
                  className="flex items-center gap-2 py-2.5 text-xs leading-snug text-muted-foreground"
                  data-claw-mcp-warning=""
                >
                  <HugeiconsIcon
                    icon={Alert02Icon}
                    strokeWidth={1.75}
                    className="size-3.5 shrink-0"
                  />
                  {t("claw.settings.mcp.warning")}
                </p>
              ) : null}
            </div>
          )}
          {tab === "apps" ? (
            <AppSuggestions
              fallback={
                apps.length === 0 && !failed && !loading ? (
                  <div className={card}>
                    <Note>{t("claw.settings.library.noApps")}</Note>
                  </div>
                ) : null
              }
            />
          ) : null}
        </div>
      </StudioSettingsSection>
    </div>
  );
}
