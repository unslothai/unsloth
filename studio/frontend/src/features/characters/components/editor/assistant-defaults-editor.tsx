// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { listKnowledgeBases } from "@/features/rag/api/rag-api";
import { Checkbox } from "@/components/ui/checkbox";
import { listMcpServers, type McpServerConfig } from "@/features/chat/api/mcp-servers-api";
import type { KnowledgeBase } from "@/features/rag/types/rag";
import { useT } from "@/i18n";
import { SettingsRow } from "@/features/settings/components/settings-row";
import { BulbIcon } from "@/lib/bulb-icon";
import { Folder02Icon } from "@/lib/folder-icons";
import { FileSearchIcon } from "@/lib/hugeicons-derived";
import {
  CodeIcon,
  Download01Icon,
  InternetIcon,
  AiTranslateIcon,
  McpServerIcon,
  MessageMultiple01Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { MAX_CONTEXT_MESSAGES } from "../../draft";
import type { AssistantSettings } from "../../types";
import { NumericValueInput, snapSliderToStep } from "@/features/model-picker/components/numeric-value-input";
import { ClampedNumberInput } from "../clamped-number-input";
import { AssistantFolderSelect } from "./assistant-folder-select";
import { ThinkingNote } from "@/features/chat/components/thinking-note";
import { useLoadedThinking } from "@/features/chat/hooks/use-loaded-thinking";
import {
  closestThinkingLevel,
  isThinkingLevel,
  THINKING_LEVELS,
  thinkingLevelLabel,
} from "@/features/chat/thinking-levels";

export const AssistantSettingsLayout = createContext<"editor" | "settings">("editor");

export const ASSISTANT_ROW_ICON = "mr-[calc(6px*var(--ui-space-scale,1))] size-[calc(18px*var(--ui-space-scale,1))]";

function rowIcon(icon: IconSvgElement): ReactNode {
  return <HugeiconsIcon icon={icon} strokeWidth={2} className={ASSISTANT_ROW_ICON} />;
}

const NO_KNOWLEDGE = "__none__";
const CHAT_DEFAULT = "__default__";
const START = {
  temperature: 0.7,
  topP: 0.95,
  topK: 40,
  minP: 0.05,
  repetitionPenalty: 1.05,
  presencePenalty: 0,
  contextMessages: 20,
} as const;

type Optional = keyof typeof START;

interface SettingsProps {
  assistant: AssistantSettings;
  name?: string;
  onChange: (assistant: AssistantSettings) => void;
}

function useAssistantSetters({ assistant, onChange }: SettingsProps) {
  const set = (patch: Partial<AssistantSettings>) => onChange({ ...assistant, ...patch });
  const optional = (key: Optional, on: boolean) => {
    const next = { ...assistant };
    if (on) next[key] = START[key];
    else delete next[key];
    onChange(next);
  };
  return { set, optional };
}

export function AssistantDefaultsEditor(props: SettingsProps) {
  const t = useT();
  return (
    <div className="flex flex-col gap-5" data-testid="assistant-defaults">
      <p className="text-ui-13 text-muted-foreground">{t("characters.assistants.defaultsHint")}</p>
      <AssistantToolSettings {...props} />
      <ThinkingPicker {...props} />
      <AssistantContextSettings {...props} />
      <AssistantSamplingSettings {...props} />
    </div>
  );
}

export function AssistantToolSettings({ mcpPicker = true, ...props }: SettingsProps & { mcpPicker?: boolean }) {
  const t = useT();
  const { assistant } = props;
  const { set } = useAssistantSetters(props);
  const settings = useContext(AssistantSettingsLayout) === "settings";
  return (
    <div className={settings ? "flex flex-col" : "flex flex-col gap-5"}>
      <Row icon={rowIcon(InternetIcon)} label={t("characters.assistants.webSearch")} hint={t("characters.assistants.webSearchHint")}
        on={Boolean(assistant.webSearch)} onToggle={(webSearch) => set({ webSearch })} />
      <Row icon={rowIcon(Download01Icon)} label={t("characters.assistants.webFetch")} hint={t("characters.assistants.webFetchHint")}
        on={Boolean(assistant.webFetch)} onToggle={(webFetch) => set({ webFetch })} />
      <Row icon={rowIcon(Telescope02Icon)} label={t("characters.assistants.deepResearch")} hint={t("characters.assistants.deepResearchHint")}
        on={Boolean(assistant.deepResearch)} onToggle={(deepResearch) => set({ deepResearch })} />
      <Row icon={rowIcon(CodeIcon)} label={t("characters.assistants.codeTools")} hint={t("characters.assistants.codeToolsHint")}
        on={Boolean(assistant.codeTools)} onToggle={(codeTools) => set({ codeTools })} />
      <Row icon={rowIcon(McpServerIcon)} label={t("characters.assistants.mcpTools")} hint={t("characters.assistants.mcpToolsHint")}
        on={Boolean(assistant.mcpTools)} onToggle={(mcpTools) => set({ mcpTools })}>
        {assistant.mcpTools && mcpPicker ? <McpServerPicker {...props} /> : null}
      </Row>
    </div>
  );
}

export function AssistantContextSettings(props: SettingsProps) {
  const t = useT();
  const { assistant } = props;
  const { set, optional } = useAssistantSetters(props);
  const [bases, setBases] = useState<KnowledgeBase[] | null>(null);
  useEffect(() => {
    let live = true;
    listKnowledgeBases().then(
      (list) => live && setBases(list),
      () => live && setBases([]),
    );
    return () => {
      live = false;
    };
  }, []);
  const missingBase = Boolean(assistant.knowledgeBaseId && bases && !bases.some((b) => b.id === assistant.knowledgeBaseId));
  const settings = useContext(AssistantSettingsLayout) === "settings";
  return (
    <div className={settings ? "flex flex-col" : "flex flex-col gap-5"}>
      <Row icon={rowIcon(MessageMultiple01Icon)} label={t("characters.assistants.contextMessages")} hint={t("characters.assistants.contextMessagesHint")}
        on={assistant.contextMessages !== undefined} onToggle={(on) => optional("contextMessages", on)}>
        {assistant.contextMessages === undefined ? null : (
          <ClampedNumberInput min={1} max={MAX_CONTEXT_MESSAGES} value={assistant.contextMessages} className="h-9 w-24"
            onChange={(contextMessages) => set({ contextMessages })} />
        )}
      </Row>
      <Field icon={rowIcon(FileSearchIcon)} label={t("characters.assistants.knowledgeBase")} hint={t("characters.assistants.knowledgeBaseHint")}>
        <Select
          value={assistant.knowledgeBaseId ?? NO_KNOWLEDGE}
          onValueChange={(value) => set({ knowledgeBaseId: value === NO_KNOWLEDGE ? undefined : value })}
        >
          <SelectTrigger size={settings ? "sm" : undefined} className={settings ? "w-48" : "w-full sm:w-80"} aria-label={t("characters.assistants.knowledgeBase")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={NO_KNOWLEDGE}>{t("characters.assistants.noKnowledgeBase")}</SelectItem>
            {missingBase ? (
              <SelectItem value={assistant.knowledgeBaseId!}>{t("characters.assistants.missingKnowledgeBase")}</SelectItem>
            ) : null}
            {(bases ?? []).map((base) => (
              <SelectItem key={base.id} value={base.id}>
                {base.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </Field>
      <Field icon={<HugeiconsIcon icon={Folder02Icon} strokeWidth={2} className={ASSISTANT_ROW_ICON} />} label={t("characters.assistants.folder")} hint={t("characters.assistants.folderHint")}>
        <AssistantFolderSelect
          value={assistant.projectId}
          name={props.name ?? ""}
          compact={settings}
          onChange={(projectId) => set({ projectId })}
        />
      </Field>
      <Field icon={rowIcon(AiTranslateIcon)} label={t("characters.assistants.replyLanguage")} hint={t("characters.assistants.replyLanguageHint")}>
        <Input
          value={assistant.replyLanguage ?? ""}
          maxLength={100}
          placeholder={t("characters.assistants.replyLanguagePlaceholder")}
          aria-label={t("characters.assistants.replyLanguage")}
          className={settings ? "h-control w-48" : "sm:w-80"}
          onChange={(event) => set({ replyLanguage: event.target.value || undefined })}
        />
      </Field>
    </div>
  );
}

export function AssistantSamplingSettings(props: SettingsProps) {
  const t = useT();
  const { assistant } = props;
  const { set, optional } = useAssistantSetters(props);
  const rows: { key: Optional; label: string; min: number; max: number; step: number }[] = [
    { key: "temperature", label: t("characters.assistants.temperature"), min: 0, max: 2, step: 0.01 },
    { key: "topP", label: t("characters.assistants.topP"), min: 0, max: 1, step: 0.01 },
    { key: "topK", label: t("characters.assistants.topK"), min: -1, max: 100, step: 1 },
    { key: "minP", label: t("characters.assistants.minP"), min: 0, max: 1, step: 0.01 },
    { key: "repetitionPenalty", label: t("characters.assistants.repetitionPenalty"), min: 1, max: 2, step: 0.01 },
    { key: "presencePenalty", label: t("characters.assistants.presencePenalty"), min: 0, max: 2, step: 0.01 },
  ];
  const settings = useContext(AssistantSettingsLayout) === "settings";
  return (
    <div className={settings ? "flex flex-col" : "flex flex-col gap-5"}>
      {rows.map((row) => (
        <SamplingRow
          key={row.key}
          label={row.label}
          hint={t("characters.assistants.modelDefaultHint")}
          value={assistant[row.key]}
          min={row.min}
          max={row.max}
          step={row.step}
          onToggle={(on) => optional(row.key, on)}
          onChange={(value) => set({ [row.key]: value })}
        />
      ))}
    </div>
  );
}

export function ThinkingPicker({
  assistant,
  onChange,
}: {
  assistant: AssistantSettings;
  onChange: (assistant: AssistantSettings) => void;
}) {
  const t = useT();
  const loaded = useLoadedThinking();
  const known = loaded?.thinks ? loaded : null;
  const levels = known && known.levels.length > 0 ? known.levels : THINKING_LEVELS;
  const saved = assistant.thinking === false ? null : assistant.thinkingEffort;
  const value =
    assistant.thinking === false ? "off" : (saved ?? (assistant.thinking ? "on" : CHAT_DEFAULT));
  const settings = useContext(AssistantSettingsLayout) === "settings";
  const select = (
      <Select
        value={value}
        onValueChange={(choice) => {
          const next = { ...assistant };
          delete next.thinkingEffort;
          if (choice === CHAT_DEFAULT) delete next.thinking;
          else next.thinking = choice !== "off";
          if (isThinkingLevel(choice)) next.thinkingEffort = choice;
          onChange(next);
        }}
      >
        <SelectTrigger size={settings ? "sm" : undefined} className={settings ? "w-48" : "w-60"} aria-label={t("characters.assistants.thinking")}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={CHAT_DEFAULT}>{t("characters.assistants.chatDefault")}</SelectItem>
          <SelectItem value="off" disabled={known !== null && !known.canTurnOff && value !== "off"}>
            {t("thinkingLevels.off")}
          </SelectItem>
          <SelectItem value="on">{t("thinkingLevels.think")}</SelectItem>
          {saved && !levels.includes(saved) && (
            <SelectItem value={saved}>
              {t("thinkingLevels.usesLevel", {
                level: thinkingLevelLabel(saved),
                closest: thinkingLevelLabel(closestThinkingLevel(saved, levels)),
              })}
            </SelectItem>
          )}
          {levels.map((level) => (
            <SelectItem key={level} value={level}>{thinkingLevelLabel(level)}</SelectItem>
          ))}
        </SelectContent>
      </Select>
  );
  const note = <ThinkingNote thinking={loaded} model={loaded?.model ?? ""} className={settings ? undefined : "-mt-0.5 text-ui-13 text-muted-foreground"} />;
  if (settings) {
    return (
      <SettingsRow icon={<BulbIcon className={ASSISTANT_ROW_ICON} />} label={t("characters.assistants.thinking")} description={t("characters.assistants.thinkingShortHint")} hint={loaded?.thinks ? undefined : t("characters.assistants.thinkingLevelsHint")}>
        {select}
      </SettingsRow>
    );
  }
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-ui-14 font-semibold text-foreground">{t("characters.assistants.thinking")}</span>
      {note}
      {select}
    </div>
  );
}

function Row({
  icon,
  label,
  hint,
  on,
  onToggle,
  children,
}: {
  icon?: ReactNode;
  label: string;
  hint: string;
  on: boolean;
  onToggle: (on: boolean) => void;
  children?: ReactNode;
}) {
  if (useContext(AssistantSettingsLayout) === "settings") {
    return (
      <SettingsRow icon={icon} label={label} description={hint} below={children ?? undefined}>
        <Switch checked={on} onCheckedChange={onToggle} aria-label={label} />
      </SettingsRow>
    );
  }
  return (
    <div className="flex flex-col gap-2">
      <label className="flex items-start justify-between gap-3">
        <span className="flex flex-col gap-0.5">
          <span className="text-ui-14 font-semibold text-foreground">{label}</span>
          <span className="text-ui-13 text-muted-foreground">{hint}</span>
        </span>
        <Switch checked={on} onCheckedChange={onToggle} aria-label={label} />
      </label>
      {children}
    </div>
  );
}

function SamplingRow({
  label,
  hint,
  value,
  min,
  max,
  step,
  onToggle,
  onChange,
}: {
  label: string;
  hint: string;
  value: number | undefined;
  min: number;
  max: number;
  step: number;
  onToggle: (on: boolean) => void;
  onChange: (value: number) => void;
}) {
  const on = value !== undefined;
  if (useContext(AssistantSettingsLayout) === "settings") {
    return (
      <SettingsRow label={label} description={hint}>
        <div className="flex items-center gap-3">
          {on ? (
            <>
              <Slider
                value={[value]}
                min={min}
                max={max}
                step={step}
                className="w-36"
                aria-label={label}
                onValueChange={([next]) => onChange(snapSliderToStep(next, step, min, max))}
              />
              <NumericValueInput value={value} min={min} max={max} step={step} onChange={onChange} ariaLabel={label} size={4} className="panel-number-input" />
            </>
          ) : null}
          <Switch checked={on} onCheckedChange={onToggle} aria-label={label} />
        </div>
      </SettingsRow>
    );
  }
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <span className="flex min-w-48 flex-col gap-0.5">
        <span className="text-ui-14 font-semibold text-foreground">{label}</span>
        <span className="text-ui-13 text-muted-foreground">{hint}</span>
      </span>
      <div className="flex min-w-0 flex-1 items-center justify-end gap-3">
        {on ? (
          <>
            <Slider
              value={[value]}
              min={min}
              max={max}
              step={step}
              className="min-w-24 max-w-72 flex-1"
              aria-label={label}
              onValueChange={([next]) => onChange(snapSliderToStep(next, step, min, max))}
            />
            <NumericValueInput value={value} min={min} max={max} step={step} onChange={onChange} ariaLabel={label} size={4} className="panel-number-input" />
          </>
        ) : null}
        <Switch checked={on} onCheckedChange={onToggle} aria-label={label} />
      </div>
    </div>
  );
}

function Field({ icon, label, hint, children }: { icon?: ReactNode; label: string; hint: string; children: ReactNode }) {
  if (useContext(AssistantSettingsLayout) === "settings") {
    return (
      <SettingsRow icon={icon} label={label} description={hint}>
        {children}
      </SettingsRow>
    );
  }
  return (
    <label className="flex flex-col gap-1.5">
      <span className="text-ui-14 font-semibold text-foreground">{label}</span>
      <span className="-mt-0.5 text-ui-13 text-muted-foreground">{hint}</span>
      {children}
    </label>
  );
}

const ALL_SERVERS = "__all__";
const SOME_SERVERS = "__some__";

function McpServerPicker({ assistant, onChange }: SettingsProps) {
  const t = useT();
  const [servers, setServers] = useState<McpServerConfig[] | null>(null);
  useEffect(() => {
    let live = true;
    listMcpServers().then(
      (list) => live && setServers(list.filter((server) => server.is_enabled)),
      () => live && setServers([]),
    );
    return () => {
      live = false;
    };
  }, []);
  const chosen = assistant.mcpServers;
  const set = (mcpServers: string[] | undefined) => {
    const next = { ...assistant };
    if (mcpServers === undefined) delete next.mcpServers;
    else next.mcpServers = mcpServers;
    onChange(next);
  };
  return (
    <div className="flex flex-col gap-2 pl-[calc(24px*var(--ui-space-scale,1))]" data-testid="assistant-mcp-servers">
      <Select value={chosen ? SOME_SERVERS : ALL_SERVERS} onValueChange={(value) => set(value === ALL_SERVERS ? undefined : [])}>
        <SelectTrigger size="sm" className="w-56" aria-label={t("characters.assistants.mcpServers")}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={ALL_SERVERS}>{t("characters.assistants.mcpAllServers")}</SelectItem>
          <SelectItem value={SOME_SERVERS}>{t("characters.assistants.mcpSomeServers")}</SelectItem>
        </SelectContent>
      </Select>
      {chosen ? (
        servers === null ? null : servers.length === 0 ? (
          <span className="text-ui-13 text-muted-foreground">{t("characters.assistants.mcpNoServers")}</span>
        ) : (
          servers.map((server) => (
            <label key={server.id} className="flex items-center gap-2 text-ui-13 text-foreground">
              <Checkbox
                checked={chosen.includes(server.id)}
                onCheckedChange={(on) =>
                  set(on === true ? [...chosen, server.id] : chosen.filter((id) => id !== server.id))
                }
              />
              {server.display_name}
            </label>
          ))
        )
      ) : null}
    </div>
  );
}
