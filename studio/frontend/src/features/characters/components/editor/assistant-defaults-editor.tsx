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

const NO_KNOWLEDGE = "__none__";
const CHAT_DEFAULT = "__default__";
const EFFORTS = ["low", "medium", "high"] as const;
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
      <div className="flex flex-col gap-1.5">
        <span className="text-ui-14 font-semibold text-foreground">{t("characters.assistants.thinking")}</span>
        <span className="-mt-0.5 text-ui-13 text-muted-foreground">{t("characters.assistants.thinkingHint")}</span>
        <div className="flex flex-wrap gap-2">
          <Select
            value={assistant.thinking === undefined ? CHAT_DEFAULT : assistant.thinking ? "on" : "off"}
            onValueChange={(value) => {
              const next = { ...assistant };
              if (value === CHAT_DEFAULT) delete next.thinking;
              else next.thinking = value === "on";
              onChange(next);
            }}
          >
            <SelectTrigger className="w-44" aria-label={t("characters.assistants.thinking")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={CHAT_DEFAULT}>{t("characters.assistants.chatDefault")}</SelectItem>
              <SelectItem value="on">{t("characters.assistants.thinkingOn")}</SelectItem>
              <SelectItem value="off">{t("characters.assistants.thinkingOff")}</SelectItem>
            </SelectContent>
          </Select>
          {assistant.thinking === false ? null : (
            <Select
              value={assistant.thinkingEffort ?? CHAT_DEFAULT}
              onValueChange={(value) => {
                const next = { ...assistant };
                if (value === CHAT_DEFAULT) delete next.thinkingEffort;
                else next.thinkingEffort = value as (typeof EFFORTS)[number];
                onChange(next);
              }}
            >
              <SelectTrigger className="w-44" aria-label={t("characters.assistants.thinkingEffort")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={CHAT_DEFAULT}>{t("characters.assistants.effortDefault")}</SelectItem>
                {EFFORTS.map((effort) => (
                  <SelectItem key={effort} value={effort}>
                    {t(`characters.assistants.effort.${effort}`)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </div>
      </div>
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
