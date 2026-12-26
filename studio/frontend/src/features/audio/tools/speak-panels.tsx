// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import { cn } from "@/lib/utils";
import { useState } from "react";
import { type AudioOptionSpec, audioVoiceLabel } from "../audio-options";
import { AudioOptionFields } from "../audio-options-fields";
import { formatVibeVoiceScript } from "../clone-policy";
import { FieldLabel } from "../components/field";
import { VoicePicker } from "../components/voice-picker";
import { useAudioVoicesStore } from "../stores/audio-voices-store";
import {
  SUPERTONIC_LANGUAGES,
  type SpeakVoiceValue,
  speakVoiceLogic,
  supertonicLanguageLogic,
  usesSavedVoice,
  vibeVoiceDialogueLogic,
} from "./panel-logic";
import type { AudioModelContext, AudioToolPanel } from "./types";

/** The model's built-in voice list, unless a saved voice is in use. */
const builtinVoiceSpecs = (
  specs: readonly AudioOptionSpec[],
  value: SpeakVoiceValue,
  ctx: AudioModelContext,
) =>
  usesSavedVoice(value, ctx)
    ? []
    : specs.filter((spec) => spec.name === ctx.voiceOption);

const MANY_VOICES = 10;

function BuiltinVoices({
  spec,
  picked,
  family,
  disabled,
  onPick,
}: {
  spec: AudioOptionSpec;
  picked: SpeakVoiceValue["builtin"];
  family: string | null;
  disabled: boolean;
  onPick: (voice: string) => void;
}) {
  const [query, setQuery] = useState("");
  const voices = (spec.values ?? []).map((id) => ({
    id,
    name: spec.name === "voice" ? audioVoiceLabel(id, family) : id,
  }));
  const words = query.trim().toLowerCase();
  const found = voices.filter(({ id, name }) =>
    `${id} ${name}`.toLowerCase().includes(words),
  );
  const current = picked ?? spec.default;
  return (
    <>
      <span className="text-ui-13 font-medium text-foreground">Voice</span>
      {voices.length > MANY_VOICES ? (
        <Input
          aria-label="Find a voice"
          placeholder="Find a voice"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      ) : null}
      <div
        role="radiogroup"
        aria-label="Voice"
        className="hover-scrollbar grid max-h-64 grid-cols-2 gap-0.5 overflow-y-auto"
      >
        {found.map(({ id, name }) => (
          <button
            key={id}
            type="button"
            // biome-ignore lint/a11y/useSemanticElements: styled as rows; the group names the choice
            role="radio"
            aria-checked={id === current}
            disabled={disabled}
            title={id}
            onClick={() => onPick(id)}
            className={cn(
              "truncate rounded-full px-3 py-1.5 text-left text-ui-13 outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
              id === current
                ? "bg-control-accent/15 font-medium text-foreground"
                : "text-foreground/85 hover:bg-wash-8",
            )}
          >
            {name}
          </button>
        ))}
      </div>
    </>
  );
}

const speakVoicePanel: AudioToolPanel<SpeakVoiceValue> = {
  ...speakVoiceLogic,
  summary: (value, specs, ctx) => {
    if (usesSavedVoice(value, ctx))
      return (
        useAudioVoicesStore
          .getState()
          .voices.find(({ id }) => id === value.voiceId)?.name ?? "Pick a voice"
      );
    const spec = specs.find(({ name }) => name === ctx.voiceOption);
    const voice = value.builtin ?? spec?.default;
    return typeof voice === "string" && voice
      ? spec?.name === "voice"
        ? audioVoiceLabel(voice, ctx.audioFamily)
        : voice
      : null;
  },
  Component: ({ value, onChange, disabled, specs, ctx }) => (
    <div className="grid gap-2">
      {ctx.audioWorkflows?.includes("clone") ? (
        <>
          {/* The voice list carries its own label. */}
          {builtinVoiceSpecs(specs, value, ctx).length === 0 ? (
            <span className="text-ui-13 font-medium text-foreground">
              Voice
            </span>
          ) : null}
          <PillTabs
            ariaLabel="Voice"
            value={value.source}
            onValueChange={(source) =>
              onChange({
                ...value,
                source: source === "saved" ? "saved" : "builtin",
              })
            }
            disabled={disabled}
            fit={true}
            compact={true}
            className="[&>button]:px-3"
            tabs={[
              { value: "builtin", label: "Built-in" },
              { value: "saved", label: "Saved" },
            ]}
          />
        </>
      ) : null}
      {usesSavedVoice(value, ctx) ? (
        <VoicePicker
          selectedId={value.voiceId}
          disabled={disabled}
          onSelect={(voice) => onChange({ ...value, voiceId: voice.id })}
          onDeselect={() => onChange({ ...value, voiceId: null })}
        />
      ) : builtinVoiceSpecs(specs, value, ctx)[0]?.values?.length ? (
        <BuiltinVoices
          spec={builtinVoiceSpecs(specs, value, ctx)[0]}
          picked={value.builtin}
          family={ctx.audioFamily}
          disabled={disabled}
          onPick={(builtin) => onChange({ ...value, builtin })}
        />
      ) : ctx.voiceOption && builtinVoiceSpecs(specs, value, ctx).length > 0 ? (
        <AudioOptionFields
          specs={builtinVoiceSpecs(specs, value, ctx)}
          values={
            value.builtin === null ? {} : { [ctx.voiceOption]: value.builtin }
          }
          onChange={(_name, builtin) =>
            onChange({ ...value, builtin: builtin ?? null })
          }
          disabled={disabled}
          family={ctx.audioFamily}
        />
      ) : (
        <p className="text-ui-12 leading-normal text-muted-foreground">
          The model's own voice, shaped by a voice description when you give
          one.
        </p>
      )}
    </div>
  ),
};

const vibeVoiceDialoguePanel: AudioToolPanel<null> = {
  ...vibeVoiceDialogueLogic,
  Component: ({ core }) => {
    const text = core?.text.trim() ?? "";
    const script = formatVibeVoiceScript(text);
    return (
      <div className="grid gap-2">
        <span className="text-ui-13 font-medium text-foreground">Dialogue</span>
        <p className="text-ui-12 leading-normal text-muted-foreground">
          This model reads a script with one line per speaker, such as “Speaker
          1: Hello.” Plain text is read by Speaker 1.
        </p>
        {text && script !== text ? (
          <pre className="max-h-24 overflow-auto whitespace-pre-wrap rounded-lg bg-muted px-3 py-2 font-mono text-ui-11p5 text-muted-foreground">
            {script}
          </pre>
        ) : null}
      </div>
    );
  },
};

const LANGUAGE_NAMES = new Intl.DisplayNames(["en"], { type: "language" });
// Radix Select cannot hold an empty value.
const DEFAULT_LANGUAGE = "__default__";

const supertonicLanguagePanel: AudioToolPanel<string> = {
  ...supertonicLanguageLogic,
  summary: (value) => (value ? (LANGUAGE_NAMES.of(value) ?? value) : "English"),
  Component: ({ value, onChange, disabled }) => (
    <div className="grid gap-2">
      <FieldLabel
        className="text-ui-13 font-medium text-foreground"
        htmlFor="supertonic-language"
      >
        Language
      </FieldLabel>
      <Select
        value={value || DEFAULT_LANGUAGE}
        onValueChange={(next) =>
          onChange(next === DEFAULT_LANGUAGE ? "" : next)
        }
        disabled={disabled}
      >
        <SelectTrigger id="supertonic-language" size="sm" className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent className="create-menu">
          <SelectItem value={DEFAULT_LANGUAGE}>English (default)</SelectItem>
          {SUPERTONIC_LANGUAGES.filter((code) => code !== "en").map((code) => (
            <SelectItem key={code} value={code}>
              {LANGUAGE_NAMES.of(code) ?? code}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <p className="text-ui-12 leading-normal text-muted-foreground">
        The language of the text, so it is pronounced right.
      </p>
    </div>
  ),
};

export const SPEAK_TOOL_PANELS = [
  speakVoicePanel,
  vibeVoiceDialoguePanel,
  supertonicLanguagePanel,
] as const;
