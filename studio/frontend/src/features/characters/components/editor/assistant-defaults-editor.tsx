// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { listKnowledgeBases } from "@/features/rag/api/rag-api";
import type { KnowledgeBase } from "@/features/rag/types/rag";
import { useT } from "@/i18n";
import { useEffect, useState, type ReactNode } from "react";
import { MAX_CONTEXT_MESSAGES } from "../../draft";
import type { AssistantSettings } from "../../types";
import { ClampedNumberInput } from "../clamped-number-input";

const NO_KNOWLEDGE = "__none__";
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
      <Row label={t("characters.assistants.temperature")} hint={t("characters.assistants.modelDefaultHint")}
        on={assistant.temperature !== undefined} onToggle={(on) => optional("temperature", on)}>
        {assistant.temperature === undefined ? null : (
          <SliderValue value={assistant.temperature} min={0} max={2} step={0.05} label={t("characters.assistants.temperature")}
            onChange={(temperature) => set({ temperature })} />
        )}
      </Row>
      <Row label={t("characters.assistants.topP")} hint={t("characters.assistants.modelDefaultHint")}
        on={assistant.topP !== undefined} onToggle={(on) => optional("topP", on)}>
        {assistant.topP === undefined ? null : (
          <SliderValue value={assistant.topP} min={0} max={1} step={0.01} label={t("characters.assistants.topP")}
            onChange={(topP) => set({ topP })} />
        )}
      </Row>
      <Row label={t("characters.assistants.webSearch")} hint={t("characters.assistants.webSearchHint")}
        on={Boolean(assistant.webSearch)} onToggle={(webSearch) => set({ webSearch })} />
      <Row label={t("characters.assistants.codeTools")} hint={t("characters.assistants.codeToolsHint")}
        on={Boolean(assistant.codeTools)} onToggle={(codeTools) => set({ codeTools })} />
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

function SliderValue({
  value,
  min,
  max,
  step,
  label,
  onChange,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  label: string;
  onChange: (value: number) => void;
}) {
  return (
    <div className="flex items-center gap-3">
      <Slider value={[value]} min={min} max={max} step={step} className="flex-1" aria-label={label} onValueChange={([next]) => onChange(next)} />
      <span className="w-10 text-right text-ui-13 tabular-nums text-muted-foreground">{value.toFixed(2)}</span>
    </div>
  );
}
