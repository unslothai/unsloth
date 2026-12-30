// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type PanelOption,
  PanelSelect,
  PanelSlider,
  PanelSwitch,
} from "@/features/create";
import { INDEX_TTS2_EMOTIONS } from "../clone-policy";
import { InstructionsField } from "../components/instructions-fields";
import { SourceBox } from "../simple/source-box";
import { useAudioClips, useAudioPageShown } from "../simple/source-context";
import {
  type CloneDescriptionValue,
  type CosyVoiceMode,
  type CosyVoiceModeValue,
  type EmotionMode,
  type EmotionValue,
  type ExpressivenessValue,
  F5_DIALECTS,
  type SpeedDialectValue,
  type TimbreOnlyValue,
  chatterboxExpressivenessLogic,
  cloneDescriptionLogic,
  cosyVoiceModeLogic,
  emotionSourceProblem,
  f5SpeedDialectLogic,
  indexTts2EmotionLogic,
  qwen3TimbreLogic,
} from "./panel-logic";
import { PanelWords } from "./panel-words";
import type { AudioToolPanel } from "./types";

const cloneDescriptionPanel: AudioToolPanel<CloneDescriptionValue> = {
  ...cloneDescriptionLogic,
  Component: ({ value, onChange, disabled }) => (
    <InstructionsField
      instructionsKind="voice"
      musicNeedsDescription={false}
      cloning={true}
      disabled={disabled}
      audioInstructions={value.instructions}
      setAudioInstructions={(instructions) =>
        onChange({ ...value, instructions })
      }
    />
  ),
};

const qwen3TimbrePanel: AudioToolPanel<TimbreOnlyValue> = {
  ...qwen3TimbreLogic,
  Component: ({ value, onChange, disabled }) => (
    <PanelSwitch
      label="Copy without its words"
      hint="Only the sound of the voice is used, so nobody has to type what the recording says. Usually a little less close to it."
      checked={value.timbreOnly}
      disabled={disabled}
      onChange={(timbreOnly) => onChange({ timbreOnly })}
    />
  ),
};

function EmotionRecording({
  value,
  onChange,
}: {
  value: EmotionValue;
  onChange: (next: EmotionValue) => void;
}) {
  const clips = useAudioClips();
  const shown = useAudioPageShown();
  return (
    <SourceBox
      ask={{
        title: "Whose mood?",
        line: "Its mood is copied, not its voice.",
        file: "Choose a file",
        first: "record",
      }}
      value={value.source}
      onChange={(source) => onChange({ ...value, source })}
      onStatus={(status) => {
        const sourceProblem = emotionSourceProblem(status);
        if (sourceProblem !== (value.sourceProblem ?? null))
          onChange({ ...value, sourceProblem });
      }}
      handle={null}
      clips={clips}
      active={shown}
      seconds={60}
      compact={true}
    />
  );
}

const indexTts2EmotionPanel: AudioToolPanel<EmotionValue> = {
  ...indexTts2EmotionLogic,
  Component: ({ value, onChange, disabled }) => (
    <>
      <PanelSelect
        label="Mood"
        hint="Without one, it keeps the mood of the voice it copies."
        value={value.mode}
        options={[
          ["text", "In your words"],
          ["audio", "From a recording"],
          ["mixer", "Mixed by hand"],
        ]}
        disabled={disabled}
        onChange={(mode) => onChange({ ...value, mode: mode as EmotionMode })}
      />
      {value.mode === "text" ? (
        <PanelWords
          id="clone-emotion-text"
          label="How it feels"
          value={value.text}
          placeholder="Excited and a little nervous"
          disabled={disabled}
          onChange={(text) => onChange({ ...value, text })}
        />
      ) : value.mode === "audio" ? (
        <EmotionRecording value={value} onChange={onChange} />
      ) : (
        INDEX_TTS2_EMOTIONS.map((emotion, index) => (
          <PanelSlider
            key={emotion.key}
            label={emotion.label}
            value={value.vector[index] ?? 0}
            min={0}
            max={1}
            step={0.05}
            disabled={disabled}
            onChange={(next) =>
              onChange({
                ...value,
                vector: INDEX_TTS2_EMOTIONS.map((_, i) =>
                  i === index ? next : (value.vector[i] ?? 0),
                ),
              })
            }
          />
        ))
      )}
      <PanelSlider
        label="How strong"
        hint="How much the mood colours the voice."
        value={value.alpha}
        min={0}
        max={1}
        step={0.05}
        disabled={disabled}
        onChange={(alpha) => onChange({ ...value, alpha })}
      />
    </>
  ),
};

const chatterboxExpressivenessPanel: AudioToolPanel<ExpressivenessValue> = {
  ...chatterboxExpressivenessLogic,
  Component: ({ value, onChange, disabled }) => (
    <>
      <PanelSlider
        label="Drama"
        hint="0.5 is natural, higher is more dramatic. A new setting takes 5 to 15 seconds longer the first time."
        value={value.exaggeration}
        min={0}
        max={2}
        step={0.05}
        initial={0.5}
        disabled={disabled}
        onChange={(exaggeration) => onChange({ ...value, exaggeration })}
      />
      <PanelSlider
        label="Talk like the recording"
        hint="How closely it follows the way the recording is spoken. Lower suits fast speakers."
        value={value.guidance}
        min={0}
        max={5}
        step={0.05}
        disabled={disabled}
        onChange={(guidance) => onChange({ ...value, guidance })}
      />
    </>
  ),
};

const cosyVoiceModePanel: AudioToolPanel<CosyVoiceModeValue> = {
  ...cosyVoiceModeLogic,
  Component: ({ value, onChange, disabled }) => (
    <>
      <PanelSelect
        label="It speaks"
        hint="Only the first one needs the words of the recording."
        value={value.mode}
        options={[
          ["zero_shot", "The same language"],
          ["cross_lingual", "Another language"],
          ["instruct", "The way you say"],
        ]}
        disabled={disabled}
        onChange={(mode) => onChange({ ...value, mode: mode as CosyVoiceMode })}
      />
      {value.mode === "instruct" && (
        <PanelWords
          id="clone-instruction"
          label="How to say it"
          value={value.instruction}
          placeholder="Slowly, in a calm and warm tone"
          disabled={disabled}
          onChange={(instruction) => onChange({ ...value, instruction })}
        />
      )}
    </>
  ),
};

const f5SpeedDialectPanel: AudioToolPanel<SpeedDialectValue> = {
  ...f5SpeedDialectLogic,
  Component: ({ value, onChange, disabled, specs }) => (
    <>
      <PanelSlider
        label="Speed"
        value={value.speed}
        min={0.5}
        max={2}
        step={0.05}
        initial={1}
        disabled={disabled}
        onChange={(speed) => onChange({ ...value, speed })}
      />
      {specs.some((spec) => spec.name === "dialect") && (
        <PanelSelect
          label="Dialect"
          value={value.dialect}
          options={F5_DIALECTS.map(
            (dialect): PanelOption => [dialect.value, dialect.label],
          )}
          disabled={disabled}
          onChange={(dialect) => onChange({ ...value, dialect })}
        />
      )}
    </>
  ),
};

export const CLONE_TOOL_PANELS = [
  cloneDescriptionPanel,
  qwen3TimbrePanel,
  indexTts2EmotionPanel,
  chatterboxExpressivenessPanel,
  cosyVoiceModePanel,
  f5SpeedDialectPanel,
] as const;
