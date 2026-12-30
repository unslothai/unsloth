// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  PanelSelect,
  PanelSlider,
  PanelSwitch,
} from "@/features/create";
import {
  CHATTERBOX_CONVERT_GUIDANCE_RANGE,
  CHATTERBOX_CONVERT_STEPS_RANGE,
  type ChatterboxConvertValue,
  type RvcValue,
  SEED_VC_ENGINES,
  SEED_VC_GUIDANCE_RANGE,
  SEED_VC_LENGTH_RANGE,
  SEED_VC_STEPS_RANGE,
  type SeedVcEngine,
  type SeedVcValue,
  type Vevo2StyleValue,
  chatterboxConvertLogic,
  rvcLogic,
  seedVcLogic,
  seedVcRoute,
  vevo2StyleLogic,
} from "./convert-panel-logic";
import type { AudioToolPanel } from "./types";

const LIKE_IT = "Higher follows the new voice more closely.";
const STEPS = "More can sound cleaner, and take longer.";

export const seedVcPanel: AudioToolPanel<SeedVcValue> = {
  ...seedVcLogic,
  Component: ({ value, onChange, disabled, ctx }) => {
    const v2 = seedVcRoute(value, ctx) === "v2_vc";
    return (
      <>
        {ctx.convertMode !== "singing" && (
          <PanelSelect
            label="Version"
            hint="Which of its own ways of listening it uses."
            value={value.engine}
            options={SEED_VC_ENGINES.map((engine) => [
              engine.value,
              engine.label,
            ])}
            disabled={disabled}
            onChange={(engine) =>
              onChange({ ...value, engine: engine as SeedVcEngine })
            }
          />
        )}
        {v2 ? (
          <>
            <PanelSlider
              label="Sound like the new voice"
              hint={LIKE_IT}
              value={value.similarity}
              min={SEED_VC_GUIDANCE_RANGE.min}
              max={SEED_VC_GUIDANCE_RANGE.max}
              step={0.05}
              disabled={disabled}
              onChange={(similarity) => onChange({ ...value, similarity })}
            />
            <PanelSlider
              label="Keep words clear"
              hint="Higher keeps the words easier to understand."
              value={value.intelligibility}
              min={SEED_VC_GUIDANCE_RANGE.min}
              max={SEED_VC_GUIDANCE_RANGE.max}
              step={0.05}
              disabled={disabled}
              onChange={(intelligibility) =>
                onChange({ ...value, intelligibility })
              }
            />
          </>
        ) : (
          <PanelSlider
            label="Sound like the new voice"
            hint={LIKE_IT}
            value={value.guidance}
            min={SEED_VC_GUIDANCE_RANGE.min}
            max={SEED_VC_GUIDANCE_RANGE.max}
            step={0.05}
            disabled={disabled}
            onChange={(guidance) => onChange({ ...value, guidance })}
          />
        )}
        <PanelSlider
          label="Length"
          hint="Times as long as the recording. Below 1 talks faster, above 1 slower."
          value={value.length}
          min={SEED_VC_LENGTH_RANGE.min}
          max={SEED_VC_LENGTH_RANGE.max}
          step={0.05}
          initial={1}
          disabled={disabled}
          onChange={(length) => onChange({ ...value, length })}
        />
        <PanelSlider
          label="Steps"
          hint={STEPS}
          value={value.steps}
          min={SEED_VC_STEPS_RANGE.min}
          max={SEED_VC_STEPS_RANGE.max}
          step={1}
          disabled={disabled}
          onChange={(steps) => onChange({ ...value, steps })}
        />
        {v2 && (
          <PanelSwitch
            label="Hide who is talking"
            hint="Makes the voice hard to recognise, instead of copying the new one."
            checked={value.anonymize}
            disabled={disabled}
            onChange={(anonymize) => onChange({ ...value, anonymize })}
          />
        )}
      </>
    );
  },
};

export const rvcPanel: AudioToolPanel<RvcValue> = {
  ...rvcLogic,
  Component: ({ value, onChange, disabled }) => (
    <>
      <PanelSlider
        label="Sound like the new voice"
        hint="Higher brings in more of its accent and texture. Too high can blur words."
        value={value.blend}
        min={0}
        max={1}
        step={0.05}
        disabled={disabled}
        onChange={(blend) => onChange({ ...value, blend })}
      />
      <PanelSlider
        label="Keep breaths and soft sounds"
        hint="From the recording. 0.5 turns it off."
        value={value.protect}
        min={0}
        max={0.5}
        step={0.01}
        disabled={disabled}
        onChange={(protect) => onChange({ ...value, protect })}
      />
      <PanelSlider
        label="Loudness of the new voice"
        hint="0 is as loud and quiet as the recording. 1 uses the new voice's own."
        value={value.rms}
        min={0}
        max={1}
        step={0.05}
        disabled={disabled}
        onChange={(rms) => onChange({ ...value, rms })}
      />
    </>
  ),
};

export const chatterboxConvertPanel: AudioToolPanel<ChatterboxConvertValue> = {
  ...chatterboxConvertLogic,
  Component: ({ value, onChange, disabled }) => (
    <>
      <PanelSlider
        label="Sound like the new voice"
        hint={LIKE_IT}
        value={value.guidance}
        min={CHATTERBOX_CONVERT_GUIDANCE_RANGE.min}
        max={CHATTERBOX_CONVERT_GUIDANCE_RANGE.max}
        step={0.05}
        disabled={disabled}
        onChange={(guidance) => onChange({ ...value, guidance })}
      />
      <PanelSlider
        label="Steps"
        hint={STEPS}
        value={value.steps}
        min={CHATTERBOX_CONVERT_STEPS_RANGE.min}
        max={CHATTERBOX_CONVERT_STEPS_RANGE.max}
        step={1}
        disabled={disabled}
        onChange={(steps) => onChange({ ...value, steps })}
      />
    </>
  ),
};

export const vevo2StylePanel: AudioToolPanel<Vevo2StyleValue> = {
  ...vevo2StyleLogic,
  Component: ({ value, onChange, disabled, ctx }) =>
    ctx.convertMode === "singing" ? null : (
      <PanelSelect
        label="Way of talking"
        hint="The new voice's takes its accent and rhythm too, and needs the words of the recording."
        value={value.style}
        options={[
          ["source", "The recording's"],
          ["target", "The new voice's"],
        ]}
        disabled={disabled}
        onChange={(style) =>
          onChange({ style: style === "target" ? "target" : "source" })
        }
      />
    ),
};

export const CONVERT_TOOL_PANELS = [
  seedVcPanel,
  rvcPanel,
  chatterboxConvertPanel,
  vevo2StylePanel,
] as const;
