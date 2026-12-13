// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { listKnowledgeBases } from "@/features/rag/api/rag-api";
import type { KnowledgeBase } from "@/features/rag/types/rag";
import { useT } from "@/i18n";
import { useEffect, useState, type ReactNode } from "react";
import { MAX_CONTEXT_MESSAGES } from "../../draft";
import { useLoadedModel } from "../../hooks/use-loaded-model";
import type { AssistantSettings } from "../../types";
import { NumericValueInput, snapSliderToStep } from "@/features/model-picker/components/numeric-value-input";
import { ClampedNumberInput } from "../clamped-number-input";
import { ThinkingNote } from "@/features/chat/components/thinking-note";
import { useLoadedThinking } from "@/features/chat/hooks/use-loaded-thinking";
import {
  closestThinkingLevel,
  isThinkingLevel,
  THINKING_LEVELS,
  thinkingLevelLabel,
} from "@/features/chat/thinking-levels";

const NO_KNOWLEDGE = "__none__";
const CHAT_DEFAULT = "__default__";
// Where a switched-on value starts; the chat's own setting applies while it is off.
const START = { temperature: 0.7, topP: 0.95, contextMessages: 20 } as const;

/** What a new one-on-one chat with this assistant starts with; each stays changeable in that chat. */
export function AssistantDefaultsEditor({
  assistant,
  onChange,
}: {
  assistant: AssistantSettings;
  onChange: (assistant: AssistantSettings) => void;
}) {
  const t = useT();
  const loadedModel = useLoadedModel();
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
  const set = (patch: Partial<AssistantSettings>) => onChange({ ...assistant, ...patch });
  const optional = <K extends "temperature" | "topP" | "contextMessages">(key: K, on: boolean) => {
    const next = { ...assistant };
    if (on) next[key] = START[key];
    else delete next[key];
    onChange(next);
  };
  const missingBase = Boolean(assistant.knowledgeBaseId && bases && !bases.some((b) => b.id === assistant.knowledgeBaseId));

  return (
    <div className="flex flex-col gap-5" data-testid="assistant-defaults">
      <p className="text-ui-13 text-muted-foreground">{t("characters.assistants.defaultsHint")}</p>
      <Row label={t("characters.assistants.webSearch")} hint={t("characters.assistants.webSearchHint")}
        on={Boolean(assistant.webSearch)} onToggle={(webSearch) => set({ webSearch })} />
      <Row label={t("characters.assistants.codeTools")} hint={t("characters.assistants.codeToolsHint")}
        on={Boolean(assistant.codeTools)} onToggle={(codeTools) => set({ codeTools })} />
      <Row label={t("characters.assistants.mcpTools")} hint={t("characters.assistants.mcpToolsHint")}
        on={Boolean(assistant.mcpTools)} onToggle={(mcpTools) => set({ mcpTools })} />
      <ThinkingPicker assistant={assistant} onChange={onChange} />
      <Row label={t("characters.assistants.contextMessages")} hint={t("characters.assistants.contextMessagesHint")}
        on={assistant.contextMessages !== undefined} onToggle={(on) => optional("contextMessages", on)}>
        {assistant.contextMessages === undefined ? null : (
          <ClampedNumberInput min={1} max={MAX_CONTEXT_MESSAGES} value={assistant.contextMessages} className="h-9 w-24"
            onChange={(contextMessages) => set({ contextMessages })} />
        )}
      </Row>
      <label className="flex flex-col gap-1.5">
        <span className="text-ui-14 font-semibold text-foreground">{t("characters.assistants.knowledgeBase")}</span>
        <span className="-mt-0.5 text-ui-13 text-muted-foreground">{t("characters.assistants.knowledgeBaseHint")}</span>
        <Select
          value={assistant.knowledgeBaseId ?? NO_KNOWLEDGE}
          onValueChange={(value) => set({ knowledgeBaseId: value === NO_KNOWLEDGE ? undefined : value })}
        >
          <SelectTrigger className="w-full sm:w-80" aria-label={t("characters.assistants.knowledgeBase")}>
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
      </label>
      <label className="flex flex-col gap-1.5">
        <span className="text-ui-14 font-semibold text-foreground">{t("characters.assistants.replyLanguage")}</span>
        <span className="-mt-0.5 text-ui-13 text-muted-foreground">{t("characters.assistants.replyLanguageHint")}</span>
        <Input
          value={assistant.replyLanguage ?? ""}
          maxLength={100}
          placeholder={t("characters.assistants.replyLanguagePlaceholder")}
          className="sm:w-80"
          onChange={(event) => set({ replyLanguage: event.target.value || undefined })}
        />
      </label>
      <div className="flex flex-col gap-1.5">
        <label htmlFor="assistant-preferred-model" className="text-ui-14 font-semibold text-foreground">
          {t("characters.assistants.preferredModel")}
        </label>
        <span className="-mt-0.5 text-ui-13 text-muted-foreground">{t("characters.assistants.preferredModelHint")}</span>
        <div className="flex flex-wrap items-center gap-2">
          <Input
            id="assistant-preferred-model"
            value={assistant.preferredModel ?? ""}
            maxLength={1000}
            placeholder="unsloth/Qwen3-8B-GGUF"
            className="sm:w-80"
            onChange={(event) => set({ preferredModel: event.target.value || undefined })}
          />
          <Button
            variant="ghost"
            size="sm"
            disabled={!loadedModel || loadedModel === assistant.preferredModel}
            onClick={() => set({ preferredModel: loadedModel ?? undefined })}
          >
            {t("characters.assistants.useLoadedModel")}
          </Button>
        </div>
      </div>
      <SamplingRow
        label={t("characters.assistants.temperature")}
        hint={t("characters.assistants.modelDefaultHint")}
        value={assistant.temperature}
        min={0}
        max={2}
        step={0.01}
        onToggle={(on) => optional("temperature", on)}
        onChange={(temperature) => set({ temperature })}
      />
      <SamplingRow
        label={t("characters.assistants.topP")}
        hint={t("characters.assistants.modelDefaultHint")}
        value={assistant.topP}
        min={0}
        max={1}
        step={0.01}
        onToggle={(on) => optional("topP", on)}
        onChange={(topP) => set({ topP })}
      />
    </div>
  );
}

/** One picker for thinking: off, on, or a level. Lists the loaded model's levels, or every level when none is loaded. */
function ThinkingPicker({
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
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-ui-14 font-semibold text-foreground">{t("characters.assistants.thinking")}</span>
      <ThinkingNote thinking={loaded} model={loaded?.model ?? ""}
        className="-mt-0.5 text-ui-13 text-muted-foreground" />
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
        <SelectTrigger className="w-60" aria-label={t("characters.assistants.thinking")}>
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
    </div>
  );
}

function Row({
  label,
  hint,
  on,
  onToggle,
  children,
}: {
  label: string;
  hint: string;
  on: boolean;
  onToggle: (on: boolean) => void;
  children?: ReactNode;
}) {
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

/** Label, slider and a typeable value on one row, like Run settings; off leaves the chat's own value. */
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
