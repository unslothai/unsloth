// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FieldHint } from "@/components/field-hint";
import { Slider } from "@/components/ui/slider";
import { useNumberDraft } from "@/hooks/use-number-draft";
import type { ReactElement, ReactNode } from "react";

export const HYPERPARAMETERS_GUIDE_URL =
  "https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide";

export function ParamsRow({
  label,
  htmlFor,
  tooltip,
  docsHref,
  children,
}: {
  label: string;
  htmlFor?: string;
  tooltip?: string;
  docsHref?: string;
  children: ReactNode;
}): ReactElement {
  return (
    <div className="flex min-h-9 items-center justify-between">
      <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
        {htmlFor ? <label htmlFor={htmlFor}>{label}</label> : label}
        {tooltip && (
          <FieldHint text={tooltip} label={label} docsHref={docsHref} />
        )}
      </span>
      {children}
    </div>
  );
}

export function ParamsSliderRow({
  label,
  tooltip,
  docsHref,
  value,
  onChange,
  min,
  max,
  step,
  disabled,
  testId,
}: {
  label: string;
  tooltip?: string;
  docsHref?: string;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step: number;
  disabled?: boolean;
  testId?: string;
}): ReactElement {
  const typed = useNumberDraft(value, (event) =>
    onChange(Number(event.target.value)),
  );
  return (
    <ParamsRow label={label} tooltip={tooltip} docsHref={docsHref}>
      <div className="flex items-center gap-3">
        <Slider
          value={[value]}
          onValueChange={([nextValue]) => onChange(nextValue)}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          data-testid={testId ? `${testId}-slider` : undefined}
          className="w-32"
        />
        <input
          {...typed}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          data-testid={testId ? `${testId}-input` : undefined}
          // w-12 fits 11px mono, not the 16px coarse-pointer focus-zoom floor.
          className="w-12 pointer-coarse:w-16 text-right font-mono text-xs font-medium bg-muted/50 border border-border rounded-full px-1.5 py-0.5 focus:outline-none focus:ring-1 focus:ring-ring disabled:opacity-50 [&::-webkit-inner-spin-button]:appearance-none"
        />
      </div>
    </ParamsRow>
  );
}
