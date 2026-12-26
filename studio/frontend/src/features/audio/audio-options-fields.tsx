// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { ParamSlider } from "@/features/chat";
import { PanelRow, PanelSelect, PanelSwitch } from "@/features/create";
import {
  type AudioOptionSpec,
  type AudioOptionValue,
  type AudioOptionValues,
  audioOptionDisplayValue,
  audioOptionFloatStep,
  audioOptionLabel,
  audioOptionUsesSlider,
  audioVoiceLabel,
  coerceAudioOptionValue,
} from "./audio-options";

/** One control per declared option, drawn from the type alone: a switch, a slider when the
 *  range is bounded and has a default (else a number box), a select, or a text box. */
export function AudioOptionFields({
  specs,
  values,
  onChange,
  disabled,
  family,
}: {
  specs: readonly AudioOptionSpec[];
  values: AudioOptionValues;
  /** `undefined` clears the option back to the model's default. */
  onChange: (name: string, value: AudioOptionValue | undefined) => void;
  disabled?: boolean;
  family?: string | null;
}) {
  return (
    <>
      {specs.map((spec) => {
        const id = `audio-option-${spec.name.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
        const label = `${audioOptionLabel(spec.name)}${spec.required ? " *" : ""}`;
        const value = audioOptionDisplayValue(spec, values);
        if (spec.type === "bool") {
          return (
            <PanelSwitch
              key={spec.name}
              label={label}
              hint={spec.description}
              checked={value === true}
              disabled={disabled}
              onChange={(checked) => onChange(spec.name, checked)}
            />
          );
        }
        if (
          audioOptionUsesSlider(spec) &&
          spec.min != null &&
          spec.max != null
        ) {
          const step =
            spec.type === "int" ? 1 : audioOptionFloatStep(spec.min, spec.max);
          return (
            <ParamSlider
              key={spec.name}
              label={label}
              value={typeof value === "number" ? value : spec.min}
              min={spec.min}
              max={spec.max}
              step={step}
              disabled={disabled}
              info={spec.description ?? undefined}
              onChange={(next) =>
                onChange(spec.name, coerceAudioOptionValue(spec, next))
              }
            />
          );
        }
        if (spec.type === "enum") {
          return (
            <PanelSelect
              key={spec.name}
              label={label}
              hint={spec.description}
              value={typeof value === "string" ? value : ""}
              placeholder="Auto"
              onChange={(next) => onChange(spec.name, next)}
              disabled={disabled}
              options={(spec.values ?? []).map((choice) => [
                choice,
                spec.name === "voice"
                  ? audioVoiceLabel(choice, family)
                  : choice,
              ])}
            />
          );
        }
        const numeric = spec.type === "int" || spec.type === "float";
        return (
          <PanelRow
            key={spec.name}
            label={label}
            hint={spec.description}
            htmlFor={id}
          >
            <div className="w-[min(calc(168px*var(--ui-space-scale,1)),60%)] shrink-0">
              <Input
                id={id}
                className="h-8 !text-ui-13"
                type={numeric ? "number" : "text"}
                inputMode={numeric ? "decimal" : undefined}
                step={spec.type === "int" ? 1 : numeric ? "any" : undefined}
                min={spec.min ?? undefined}
                max={spec.max ?? undefined}
                // As typed: clamping mid-entry breaks multi-digit input. The request clamps.
                value={
                  values[spec.name] === undefined
                    ? ""
                    : String(values[spec.name])
                }
                placeholder={
                  spec.default != null ? String(spec.default) : "Auto"
                }
                disabled={disabled}
                onChange={(event) => {
                  const raw = event.target.value;
                  if (raw === "") {
                    onChange(spec.name, undefined);
                  } else if (!numeric) {
                    onChange(spec.name, raw);
                  } else if (Number.isFinite(Number(raw))) {
                    onChange(spec.name, Number(raw));
                  }
                }}
              />
            </div>
          </PanelRow>
        );
      })}
    </>
  );
}
