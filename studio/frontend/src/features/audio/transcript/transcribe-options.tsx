// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useId } from "react";

import { Input } from "@/components/ui/input";
import { PanelField, PanelSelect, PanelSwitch } from "@/features/create";
import { LINK } from "../simple/look";
import { useAudioTranscribeStore } from "../stores/audio-transcribe-store";
import {
  SPEAKERS_MODEL_NAME,
  type TranscribeSwitch,
  type TranscribeSwitches,
} from "../transcribe-capabilities";
import { transcribeLanguageFor } from "../transcribe-languages";

// A select cannot hold an empty value, so "detect" travels as this.
const AUTO = "__auto__";

function Toggle({
  name,
  label,
  value,
  disabled,
}: {
  name: "timestamps" | "speakers";
  label: string;
  value: TranscribeSwitch;
  disabled: boolean;
}) {
  if (value.disabled && !value.always) return null;
  return (
    <PanelSwitch
      label={label}
      hint={value.hint}
      checked={value.checked || value.always === true}
      disabled={disabled || value.always}
      onChange={(on) => useAudioTranscribeStore.setState({ [name]: on })}
    />
  );
}

function Line({
  label,
  hint,
  value,
  placeholder,
  maxLength,
  disabled,
  onChange,
}: {
  label: string;
  hint: string;
  value: string;
  placeholder: string;
  maxLength: number;
  disabled: boolean;
  onChange: (next: string) => void;
}) {
  const id = useId();
  return (
    <PanelField label={label} hint={hint}>
      <Input
        id={id}
        aria-label={label}
        value={value}
        placeholder={placeholder}
        maxLength={maxLength}
        disabled={disabled}
        autoComplete="off"
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
      />
    </PanelField>
  );
}

export function TranscribeOptions({
  switches,
  languages,
  disabled,
  onUseSpeakersModel,
}: {
  switches: TranscribeSwitches;
  languages: readonly { code: string; name: string }[];
  disabled: boolean;
  onUseSpeakersModel: () => void;
}) {
  const { language, speakerAccent, vocabulary } = useAudioTranscribeStore();
  return (
    <>
      {languages.length > 1 && (
        <PanelSelect
          label="Language"
          hint="Picking it helps with short or noisy recordings."
          value={transcribeLanguageFor(language, languages) || AUTO}
          options={languages.map(({ code, name }) => [
            code || AUTO,
            code ? name : "Any language",
          ])}
          disabled={disabled}
          onChange={(next) =>
            useAudioTranscribeStore.setState({
              language: next === AUTO ? "" : next,
            })
          }
        />
      )}
      <Toggle
        name="timestamps"
        label="Times for subtitles"
        value={switches.timestamps}
        disabled={disabled}
      />
      <Toggle
        name="speakers"
        label="Who is speaking"
        value={switches.speakers}
        disabled={disabled}
      />
      {switches.speakers.suggestSpeakersModel === true && (
        <p className="text-pretty text-ui-13 text-muted-foreground">
          More than one voice?{" "}
          <button
            type="button"
            disabled={disabled}
            onClick={onUseSpeakersModel}
            className={LINK}
          >
            Use {SPEAKERS_MODEL_NAME}
          </button>{" "}
          to tell them apart, about 1 GB.
        </p>
      )}
      {switches.request.takesWords && (
        <Line
          label="Names and unusual words"
          hint="The model listens for these, so they come out spelled right."
          value={vocabulary}
          placeholder="Priya, propolis, Llanfair"
          maxLength={2000}
          disabled={disabled}
          onChange={(next) =>
            useAudioTranscribeStore.setState({ vocabulary: next })
          }
        />
      )}
      {!switches.accent.disabled && (
        <Line
          label="Accent"
          hint={switches.accent.hint}
          value={speakerAccent}
          placeholder="Scottish English"
          maxLength={200}
          disabled={disabled}
          onChange={(next) =>
            useAudioTranscribeStore.setState({ speakerAccent: next })
          }
        />
      )}
    </>
  );
}
