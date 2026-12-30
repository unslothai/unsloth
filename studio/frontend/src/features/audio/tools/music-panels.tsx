// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type PanelOption,
  PanelSelect,
  PanelSlider,
  PanelSwitch,
} from "@/features/create";
import {
  ACE_STEP_BPM,
  ACE_STEP_KEYS,
  ACE_STEP_TIME_SIGNATURES,
  type AceStepMusicalValue,
  STABLE_AUDIO_SAMPLERS,
  type StableAudioSamplerValue,
  YUE_COT_LABELS,
  type YueCompositionValue,
  type YueCot,
  aceStepMusicalLogic,
  stableAudioSamplerLogic,
  stepsRange,
  yueCompositionLogic,
} from "./music-panel-logic";
import { PanelWords } from "./panel-words";
import type { AudioToolPanel } from "./types";

/** Radix forbids an empty item value. */
const AUTO = "auto";

function AutoSelect({
  label,
  hint,
  value,
  onChange,
  options,
  disabled,
}: {
  label: string;
  hint?: string;
  value: string;
  onChange: (next: string) => void;
  options: readonly { value: string; label: string }[];
  disabled: boolean;
}) {
  return (
    <PanelSelect
      label={label}
      hint={hint}
      value={value || AUTO}
      options={[
        [AUTO, "Any"],
        ...options.map((option): PanelOption => [option.value, option.label]),
      ]}
      disabled={disabled}
      onChange={(next) => onChange(next === AUTO ? "" : next)}
    />
  );
}

export const aceStepMusicalPanel: AudioToolPanel<AceStepMusicalValue> = {
  ...aceStepMusicalLogic,
  Component: ({ value, onChange, disabled }) => (
    <>
      <PanelSwitch
        label="Set the tempo"
        checked={value.bpm !== null}
        disabled={disabled}
        onChange={(on) =>
          onChange({ ...value, bpm: on ? ACE_STEP_BPM.default : null })
        }
      />
      {value.bpm !== null && (
        <PanelSlider
          label="Beats a minute"
          value={value.bpm}
          min={ACE_STEP_BPM.min}
          max={ACE_STEP_BPM.max}
          step={1}
          disabled={disabled}
          onChange={(bpm) => onChange({ ...value, bpm })}
        />
      )}
      <AutoSelect
        label="Key"
        value={value.keyscale}
        onChange={(keyscale) => onChange({ ...value, keyscale })}
        options={ACE_STEP_KEYS.map((key) => ({ value: key, label: key }))}
        disabled={disabled}
      />
      <AutoSelect
        label="Time signature"
        value={value.timesignature}
        onChange={(timesignature) => onChange({ ...value, timesignature })}
        options={ACE_STEP_TIME_SIGNATURES}
        disabled={disabled}
      />
      <AutoSelect
        label="Sampler"
        hint="How the sound is worked out. Heun is smoother and slower."
        value={value.sampler}
        onChange={(sampler) => onChange({ ...value, sampler })}
        options={[
          { value: "euler", label: "Euler" },
          { value: "heun", label: "Heun" },
        ]}
        disabled={disabled}
      />
      <PanelWords
        id="music-avoid"
        label="Keep out"
        hint="Sounds or styles you don't want to hear."
        value={value.avoid}
        placeholder="Distorted guitar, shouting"
        disabled={disabled}
        onChange={(avoid) => onChange({ ...value, avoid })}
      />
    </>
  ),
};

export const yueCompositionPanel: AudioToolPanel<YueCompositionValue> = {
  ...yueCompositionLogic,
  Component: ({ value, onChange, disabled }) => (
    <PanelSelect
      label="Plan it first"
      hint="Working out the melody and the arrangement before the sound makes a song hold together better, and takes longer."
      value={value.cot}
      options={(Object.keys(YUE_COT_LABELS) as YueCot[]).map((cot) => [
        cot,
        YUE_COT_LABELS[cot],
      ])}
      disabled={disabled}
      onChange={(cot) => onChange({ cot: cot as YueCot })}
    />
  ),
};

export const stableAudioSamplerPanel: AudioToolPanel<StableAudioSamplerValue> =
  {
    ...stableAudioSamplerLogic,
    Component: ({ value, onChange, disabled, specs }) => {
      const steps = stepsRange(specs);
      return (
        <>
          <AutoSelect
            label="Sampler"
            hint="How the sound is worked out."
            value={value.sampler}
            onChange={(sampler) => onChange({ ...value, sampler })}
            options={STABLE_AUDIO_SAMPLERS}
            disabled={disabled}
          />
          <PanelSlider
            label="Steps"
            hint="More can sound cleaner, and take longer."
            value={value.steps ?? steps.default}
            min={steps.min}
            max={steps.max}
            step={1}
            initial={steps.default}
            disabled={disabled}
            onChange={(next) => onChange({ ...value, steps: next })}
          />
        </>
      );
    },
  };

export const MUSIC_TOOL_PANELS = [
  aceStepMusicalPanel,
  yueCompositionPanel,
  stableAudioSamplerPanel,
] as const;
