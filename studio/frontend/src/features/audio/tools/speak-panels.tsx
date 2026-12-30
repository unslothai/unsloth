// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type PanelOption, PanelSelect } from "@/features/create";
import { optionVoiceLabel } from "../audio-options";
import { AudioOptionFields } from "../audio-options-fields";
import { VoiceList } from "../components/voice-list";
import { readyMade } from "../records/voice-cards";
import { useAudioVoicesStore } from "../stores/audio-voices-store";
import {
  SUPERTONIC_LANGUAGES,
  type SpeakVoiceValue,
  speakVoiceLogic,
  supertonicLanguageLogic,
  usesSavedVoice,
} from "./panel-logic";
import type { AudioToolPanel } from "./types";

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
        ? readyMade(voice, optionVoiceLabel(spec, voice, ctx.audioFamily)).name
        : voice
      : null;
  },
  Component: ({ value, onChange, disabled, specs, ctx }) => {
    const spec = specs.find(({ name }) => name === ctx.voiceOption);
    const ready = (spec?.values ?? []).map((id) =>
      readyMade(
        String(id),
        spec?.name === "voice"
          ? optionVoiceLabel(spec, String(id), ctx.audioFamily)
          : String(id),
      ),
    );
    if (spec && ready.length === 0)
      return (
        <AudioOptionFields
          specs={[spec]}
          values={value.builtin === null ? {} : { [spec.name]: value.builtin }}
          onChange={(_name, builtin) =>
            onChange({ source: "builtin", voiceId: null, builtin: builtin ?? null })
          }
          disabled={disabled}
          family={ctx.audioFamily}
        />
      );
    const builtin = value.builtin ?? spec?.default;
    return (
      <VoiceList
        speaker={{
          model: ctx.modelId ?? null,
          voiceOption: ctx.voiceOption ?? null,
          clones: ctx.audioWorkflows?.includes("clone") === true,
        }}
        ready={ready}
        picked={
          usesSavedVoice(value, ctx)
            ? value.voiceId
            : ready.length > 0 && builtin
              ? `made:${builtin}`
              : null
        }
        disabled={disabled}
        onPick={(voice) =>
          onChange(
            voice?.saved
              ? { ...value, source: "saved", voiceId: voice.saved.id }
              : {
                  source: "builtin",
                  voiceId: null,
                  builtin: voice?.option ?? null,
                },
          )
        }
      />
    );
  },
};

const LANGUAGE_NAMES = new Intl.DisplayNames(["en"], { type: "language" });

const supertonicLanguagePanel: AudioToolPanel<string> = {
  ...supertonicLanguageLogic,
  summary: (value) => (value ? (LANGUAGE_NAMES.of(value) ?? value) : "English"),
  Component: ({ value, onChange, disabled }) => (
    <PanelSelect
      label="Language"
      hint="What the text is written in, so it is said right."
      value={value || "en"}
      options={SUPERTONIC_LANGUAGES.map((code): PanelOption => [
        code,
        LANGUAGE_NAMES.of(code) ?? code,
      ])}
      disabled={disabled}
      onChange={(next) => onChange(next === "en" ? "" : next)}
    />
  ),
};

export const SPEAK_TOOL_PANELS = [
  speakVoicePanel,
  supertonicLanguagePanel,
] as const;
