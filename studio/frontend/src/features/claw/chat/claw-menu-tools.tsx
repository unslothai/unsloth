// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  ArrowDown01Icon,
  Clock01Icon,
  ImageIcon,
  McpServerIcon,
  Scroll01Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Fragment, type ReactElement, type ReactNode, type SyntheticEvent, useEffect, useState } from "react";
import {
  PLUS_ITEM_DESCRIPTIONS,
  PlusItemText,
  PlusMenuGroup,
  PlusMenuSection,
  PlusMenuSettingsButton,
  PlusSubContent,
  afterPlusPanelCloses,
  matchesPlusQuery,
  plusHeadingLabel,
  plusMenuGroups,
  plusOffText,
} from "@/components/assistant-ui/plus-menu-parts";
import {
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import {
  type McpServerConfig,
  SkillsMenuBody,
  generatorRepo,
  listMcpServers,
  readyImageModel,
  useCreateImageStore,
  useMcpServersDialogStore,
} from "@/features/chat";
import { ConnectorLogo } from "@/features/connectors";
import { type KnowledgeBase, listKnowledgeBases } from "@/features/rag";
import { useSettingsDialogStore } from "@/features/settings";
import { useT } from "@/i18n";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { FileSearchIcon } from "@/lib/hugeicons-derived";
import { InternetGlyph } from "@/lib/internet-icon";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { MenuTickIcon } from "@/lib/tick-icon";
import { useClawSettings } from "../settings/use-claw-settings";
import { type AgentMenuItemId, useAgentMenuPrefsStore } from "../menu-prefs-store";
import { useAgentMenuHeadings } from "../settings/menu-section";
import { useClawStore } from "../store";
import type { ClawSettings } from "../types";
import { openClawImagePicker } from "./use-claw-image-pick";
import { useClawView } from "./use-claw-view";

const ON = "text-primary font-medium";
const SUB_WIDTH = "w-[calc(232px*var(--ui-space-scale,1))]";

function Glyph({ icon }: { icon: IconSvgElement }): ReactElement {
  return <HugeiconsIcon icon={icon} strokeWidth={2} />;
}

function ToggleRow({
  icon,
  label,
  name,
  description,
  on,
  searching,
  onChange,
}: {
  icon: ReactNode;
  label: string;
  name: string;
  description: string;
  on: boolean;
  searching: boolean;
  onChange: (on: boolean) => void;
}): ReactElement {
  return (
    <DropdownMenuItem className={on ? ON : undefined} onSelect={() => onChange(searching || !on)}>
      {icon}
      <PlusItemText label={label} description={on ? plusOffText(name) : description} />
    </DropdownMenuItem>
  );
}

function PickRow({
  icon,
  label,
  on,
  onPick,
}: { icon?: ReactNode; label: string; on: boolean; onPick: () => void }): ReactElement {
  return (
    <DropdownMenuItem
      className={on ? ON : undefined}
      onSelect={(event) => {
        event.preventDefault();
        onPick();
      }}
    >
      {icon}
      <span className="truncate">{label}</span>
      {on ? <HugeiconsIcon icon={MenuTickIcon} strokeWidth={2} className="ml-auto" /> : null}
    </DropdownMenuItem>
  );
}

export function ClawMenuSettingsButton(): ReactElement {
  return (
    <PlusMenuSettingsButton
      onOpen={() => useSettingsDialogStore.getState().openDialog("agent", { scrollTarget: "agent-menu" })}
    />
  );
}

const hold = (event: SyntheticEvent) => {
  event.stopPropagation();
  event.preventDefault();
};

function CreateImageRow({
  model,
  onModel,
  insert,
}: {
  model: string | null;
  onModel: (model: string) => void;
  insert: (text: string) => void;
}): ReactElement {
  const t = useT();
  const chatPick = useCreateImageStore((state) => state.generator);
  const [loaded, setLoaded] = useState<{ ready: boolean; name: string | null }>({ ready: false, name: null });
  useEffect(() => {
    let live = true;
    void readyImageModel().then((next) => live && setLoaded(next));
    return () => {
      live = false;
    };
  }, []);
  const known = model ?? loaded.name ?? chatPick;
  return (
    <DropdownMenuItem
      onSelect={(event) => {
        if (!known && !loaded.ready) {
          event.preventDefault();
          openClawImagePicker();
          return;
        }
        if (known && known !== model) onModel(known);
        insert(t("claw.menu.imagePrompt"));
      }}
      data-claw-create-image=""
    >
      <Glyph icon={ImageIcon} />
      <PlusItemText label={t("settings.chat.menu.createImage")} description={PLUS_ITEM_DESCRIPTIONS.createImage} />
      {known ? (
        // A span, not a button: it sits inside a menu row.
        <span
          role="button"
          tabIndex={-1}
          title={t("claw.menu.changeImageModel")}
          aria-label={t("claw.menu.changeImageModel")}
          className="ml-auto flex min-w-0 max-w-[45%] shrink-0 cursor-pointer items-center gap-1 text-ui-12 text-muted-foreground hover:text-foreground"
          onPointerDown={hold}
          onPointerUp={hold}
          onClick={(event) => {
            hold(event);
            openClawImagePicker();
          }}
        >
          <span className="truncate">{generatorRepo(known).split("/").pop()?.replace(/-GGUF$/i, "")}</span>
          <HugeiconsIcon icon={ArrowDown01Icon} strokeWidth={2} className="size-3 shrink-0" />
        </span>
      ) : null}
    </DropdownMenuItem>
  );
}

/** The + menu's rows in the order and sections set in Settings; `own` rows come from the composer. */
export function ClawMenuGroups({
  query,
  insert,
  own,
  onRows,
}: {
  query: string;
  insert: (text: string) => void;
  own: Partial<Record<AgentMenuItemId, ReactNode>>;
  onRows: (any: boolean) => void;
}): ReactElement {
  const t = useT();
  const { setPane } = useClawView();
  const { settings, save } = useClawSettings();
  const [servers, setServers] = useState<McpServerConfig[]>([]);
  const [bases, setBases] = useState<KnowledgeBase[]>([]);
  useEffect(() => {
    listMcpServers().then(setServers, () => setServers([]));
    listKnowledgeBases().then(setBases, () => setBases([]));
  }, []);
  const { order, pins, headingLabels } = useAgentMenuPrefsStore();
  const headings = useAgentMenuHeadings();
  const searching = query !== "";
  const label = {
    web: t("settings.chat.menu.webSearch"),
    image: t("settings.chat.menu.createImage"),
    research: t("settings.chat.menu.deepResearch"),
    job: t("claw.menu.scheduleJob"),
    browser: t("settings.chat.menu.browserUse"),
    files: t("claw.settings.studio.knowledge"),
    skills: t("skills.title"),
    apps: t("settings.chat.menu.connectedApps"),
  };
  const matches = (key: string, words: string) => !searching || matchesPlusQuery(key, query, words);
  const tools = settings ? toolRows(settings) : {};
  const rows: Partial<Record<AgentMenuItemId, ReactNode>> = { ...own, ...tools };
  const groups = plusMenuGroups<AgentMenuItemId>(order)
    .map(({ heading, items }) => ({ heading, items: items.filter((id) => pins[id] && rows[id]) }))
    .filter(({ items }) => items.length > 0);
  // Nothing to show until the settings load is not the same as nothing found.
  const any = !settings || groups.length > 0;
  useEffect(() => onRows(any), [any, onRows]);

  function toolRows(settings: ClawSettings): Partial<Record<AgentMenuItemId, ReactNode>> {
  const base = bases.some((entry) => entry.id === settings.knowledge.base) ? settings.knowledge.base : null;
  const setServer = (id: string, on: boolean) => {
    const rest = settings.mcp.chat.filter((entry) => entry !== id);
    void save({ mcp: { chat: on ? [...rest, id] : rest } });
  };
  const newJob = () =>
    afterPlusPanelCloses(() => {
      useClawStore.setState({ newJobOpen: true });
      setPane("jobs");
    });
  const apps = servers.filter((server) => server.is_enabled && server.connector_id);
  const mcp = servers.filter((server) => server.is_enabled && !server.connector_id);
  const serverRows = (list: McpServerConfig[]) =>
    list.map((server) => {
      const on = settings.mcp.chat.includes(server.id);
      return (
        <PickRow
          key={server.id}
          icon={
            <ConnectorLogo
              connectorId={server.connector_id}
              name={server.display_name}
              serverId={server.id}
              className="size-[calc(16px*var(--ui-space-scale,1))]"
            />
          }
          label={server.display_name}
          on={on}
          onPick={() => setServer(server.id, !on)}
        />
      );
    });
    return {
      webSearch: matches("webSearch", label.web) ? (
        <ToggleRow
          icon={<InternetGlyph />}
          label={label.web}
          name="Web search"
          description={PLUS_ITEM_DESCRIPTIONS.webSearch}
          on={settings.web.chat}
          searching={searching}
          onChange={(chat) => void save({ web: { chat } })}
        />
      ) : null,
      chatWithFiles: bases.length > 0 && matches("chatWithFiles", label.files) ? (
        <DropdownMenuSub>
          <DropdownMenuSubTrigger className={base ? ON : undefined}>
            <Glyph icon={FileSearchIcon} />
            <PlusItemText label={label.files} description={PLUS_ITEM_DESCRIPTIONS.chatWithFiles} />
          </DropdownMenuSubTrigger>
          <PlusSubContent collisionPadding={16} className={SUB_WIDTH}>
            {[{ id: null, name: t("claw.settings.studio.knowledgeNone") }, ...bases].map((entry) => (
              <PickRow
                key={entry.id ?? "none"}
                label={entry.name}
                on={entry.id === base}
                onPick={() => void save({ knowledge: { base: entry.id } })}
              />
            ))}
          </PlusSubContent>
        </DropdownMenuSub>
      ) : null,
      skills: matches("skills", label.skills) ? (
        <DropdownMenuSub>
          <DropdownMenuSubTrigger className={settings.skills.enabled ? ON : undefined} data-claw-skills="">
            <Glyph icon={Scroll01Icon} />
            <PlusItemText label={label.skills} description={PLUS_ITEM_DESCRIPTIONS.skills} />
          </DropdownMenuSubTrigger>
          <PlusSubContent collisionPadding={16} className={SUB_WIDTH}>
            <SkillsMenuBody
              power={{ on: settings.skills.enabled, setOn: (enabled) => void save({ skills: { enabled } }) }}
              onEnable={() => {
                if (!settings.skills.enabled) void save({ skills: { enabled: true } });
              }}
              onManage={() => afterPlusPanelCloses(() => useClawStore.setState({ skillsOpen: true }))}
            />
          </PlusSubContent>
        </DropdownMenuSub>
      ) : null,
      browserUse: matches("browserUse", label.browser) ? (
        <ToggleRow
          icon={<Glyph icon={CursorInWindowIcon} />}
          label={label.browser}
          name="Browser use"
          description={PLUS_ITEM_DESCRIPTIONS.browserUse}
          on={settings.browser.chat}
          searching={searching}
          onChange={(chat) => void save({ browser: { chat } })}
        />
      ) : null,
      mcp: matches("mcp", [label.apps, ...servers.map((server) => server.display_name)].join(" ")) ? (
        <DropdownMenuSub>
          <DropdownMenuSubTrigger
            className={servers.some((server) => settings.mcp.chat.includes(server.id)) ? ON : undefined}
            data-claw-apps=""
          >
            <Glyph icon={ConnectorPlugIcon} />
            <PlusItemText label={label.apps} description={t("claw.menu.appsHint")} />
          </DropdownMenuSubTrigger>
          <PlusSubContent collisionPadding={16} className={SUB_WIDTH}>
            {apps.length > 0 ? (
              <>
                <DropdownMenuLabel>{label.apps}</DropdownMenuLabel>
                {serverRows(apps)}
                <DropdownMenuSeparator />
              </>
            ) : null}
            {mcp.length > 0 ? (
              <>
                <DropdownMenuLabel>MCP Servers</DropdownMenuLabel>
                {serverRows(mcp)}
                <DropdownMenuSeparator />
              </>
            ) : null}
            <DropdownMenuItem
              onSelect={() => afterPlusPanelCloses(() => useSettingsDialogStore.getState().openDialog("connectors"))}
            >
              <Glyph icon={ConnectorPlugIcon} />
              {t("settings.connectors.manageApps")}
            </DropdownMenuItem>
            <DropdownMenuItem
              onSelect={() => afterPlusPanelCloses(() => useMcpServersDialogStore.getState().setOpen(true))}
            >
              <Glyph icon={McpServerIcon} />
              {t("shell.commandPalette.manageMcpServers")}
            </DropdownMenuItem>
          </PlusSubContent>
        </DropdownMenuSub>
      ) : null,
      createImage: matches("createImage", label.image) ? (
        <CreateImageRow
          model={settings.images.model}
          onModel={(model) => void save({ images: { model } })}
          insert={insert}
        />
      ) : null,
      deepResearch: matches("deepResearch", label.research) ? (
        <DropdownMenuItem onSelect={() => insert("/research ")}>
          <Glyph icon={Telescope02Icon} />
          <PlusItemText label={label.research} description={PLUS_ITEM_DESCRIPTIONS.deepResearch} />
        </DropdownMenuItem>
      ) : null,
      scheduleJob: matches("", `${label.job} reminder scheduled task`) ? (
        <DropdownMenuItem onSelect={newJob} data-claw-schedule-job="">
          <Glyph icon={Clock01Icon} />
          <PlusItemText label={label.job} description={t("claw.menu.scheduleHint")} />
        </DropdownMenuItem>
      ) : null,
    };
  }

  return (
    <>
      {groups.map(({ heading, items }) => (
        <PlusMenuGroup key={heading ?? "top"}>
          {heading && !query ? (
            <PlusMenuSection>{plusHeadingLabel(heading, { ...headings, ...headingLabels })}</PlusMenuSection>
          ) : null}
          {items.map((id) => (
            <Fragment key={id}>{rows[id]}</Fragment>
          ))}
        </PlusMenuGroup>
      ))}
    </>
  );
}
