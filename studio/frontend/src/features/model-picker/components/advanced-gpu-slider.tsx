// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, type Ref, createContext, useContext } from "react";
import { InfoHint } from "@/components/ui/info-hint";
import { Slider } from "@/components/ui/slider";
import { useSliderDraft } from "@/hooks/use-slider-draft";
import {
  NumericValueInput,
  type NumericValueInputHandle,
} from "./numeric-value-input";

const ROW_CLASS = "flex min-h-8 items-center justify-between gap-3";
const LABEL_CLASS =
  "min-w-0 truncate text-ui-13 font-medium leading-[1.25] tracking-nav text-foreground";
/** The narrow Run settings sidebar has no room for the slider beside the label and value. */
export const GpuSliderStackedContext = createContext(true);

const NUMBER_INPUT_CLASS =
  "panel-field h-8 w-[calc(84px*var(--ui-space-scale,1))] shrink-0";

export function AdvancedGpuSlider({
  label,
  value,
  min,
  max,
  onChange,
  onDraft,
  format,
  info,
  inputRef,
  step = 1,
  disabled = false,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  onChange: (value: number) => void;
  onDraft?: (value: number | null) => void;
  format?: (value: number) => string | undefined;
  info?: ReactNode;
  inputRef?: Ref<NumericValueInputHandle>;
  step?: number;
  disabled?: boolean;
}) {
  const stacked = useContext(GpuSliderStackedContext);
  const { draft, sliderProps } = useSliderDraft(value, onChange, onDraft);
  const shown = draft ?? value;
  const input = (
    <NumericValueInput
      ref={inputRef}
      value={shown}
      min={min}
      max={max}
      step={step}
      onChange={onChange}
      displayValue={format?.(shown)}
      ariaLabel={label}
      className={NUMBER_INPUT_CLASS}
      fixedWidth={true}
      size={8}
      disabled={disabled}
    />
  );
  const slider = (
    <Slider
      min={min}
      max={max}
      step={step}
      {...sliderProps}
      aria-label={label}
      disabled={disabled}
      className={stacked ? undefined : "ml-12 mr-7 min-w-0 flex-1"}
    />
  );
  if (!stacked) {
    // Context Length's row: the hint floats after the label, so the slider's gap counts from its text.
    return (
      <div className="config-row flex min-h-8 items-center">
        <div className="relative flex shrink-0 items-center">
          <span className={LABEL_CLASS}>{label}</span>
          {info && (
            <span className="absolute left-full ml-1.5 flex items-center">
              <InfoHint>{info}</InfoHint>
            </span>
          )}
        </div>
        {slider}
        <div className="ml-auto flex shrink-0 items-center">{input}</div>
      </div>
    );
  }
  return (
    <div className="space-y-2">
      <div className={ROW_CLASS}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS}>{label}</span>
          {info && <InfoHint>{info}</InfoHint>}
        </div>
        {input}
      </div>
      {slider}
    </div>
  );
}
