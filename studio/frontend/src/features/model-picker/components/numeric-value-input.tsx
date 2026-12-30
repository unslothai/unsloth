// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { normalizeTypedNumber } from "@/lib/typed-number";
import { cn } from "@/lib/utils";
import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";

export function snapToStep(
  value: number,
  step: number,
  min?: number,
  max?: number,
): number {
  const lo = min ?? Number.NEGATIVE_INFINITY;
  const hi = max ?? Number.POSITIVE_INFINITY;
  const clamped = Math.min(Math.max(value, lo), hi);
  // Endpoints are valid off the step grid.
  if (clamped === hi) return hi;
  const stepStr = String(step);
  const decimals = stepStr.includes(".") ? stepStr.split(".")[1].length : 0;
  const base = Number.isFinite(lo) ? lo : 0;
  const snapped = base + Math.round((clamped - base) / step) * step;
  const reclamped = Math.min(Math.max(snapped, lo), hi);
  return Number(reclamped.toFixed(decimals));
}

// Radix can't reach an off-grid max; the tolerance absorbs float error.
export function snapSliderToStep(value: number, step: number, min: number, max: number): number {
  return value > min && value > max - step + step * 1e-9
    ? max
    : snapToStep(value, step, min, max);
}

function sanitizeNumeric(raw: string, allowNegative: boolean): string {
  const sign = allowNegative && raw.startsWith("-") ? "-" : "";
  return `${sign}${raw.replace(/[^\d.,]/g, "")}`;
}

export type NumericValueInputHandle = {
  commit: () => number | null;
};

export const NumericValueInput = forwardRef<
  NumericValueInputHandle,
  {
    value: number;
    min?: number;
    max?: number;
    step: number;
    onChange: (v: number) => void;
    displayValue?: string;
    formatValue?: (v: number) => string;
    derived?: boolean;
    className?: string;
    ariaLabel?: string;
    size?: number;
    disabled?: boolean;
    fixedWidth?: boolean;
    emptyOnFocus?: boolean;
    placeholder?: string;
  }
>(function NumericValueInput(
  {
    value,
    min,
    max,
    step,
    onChange,
    displayValue,
    formatValue,
    derived = false,
    className,
    ariaLabel,
    size: sizeAttr,
    disabled = false,
    fixedWidth = false,
    emptyOnFocus = false,
    placeholder,
  },
  ref,
) {
  const [focused, setFocused] = useState(false);
  const [draft, setDraft] = useState("");
  const cancelBlurCommitRef = useRef(false);
  const draftRef = useRef("");
  const dirtyRef = useRef(false);
  // A same-click Load sees a stale value after blur.
  const lastBlurCommittedRef = useRef<number | null>(null);

  // Every render: Reset may keep value.
  useEffect(() => {
    lastBlurCommittedRef.current = null;
  });

  const isEdit = (final: number) =>
    final !== value || displayValue != null || derived;

  const commitDraft = (typed: string): number | null => {
    const raw = normalizeTypedNumber(typed, Number.isInteger(step));
    const parsed = Number.parseFloat(raw);
    if (!Number.isFinite(parsed)) {
      return null;
    }
    const shown = parsed === value;
    if (shown && ((max != null && parsed > max) || (min != null && parsed < min))) {
      return null;
    }
    const final = shown ? parsed : snapToStep(parsed, step, min, max);
    if (isEdit(final)) {
      onChange(final);
    }
    return final;
  };

  useImperativeHandle(
    ref,
    () => ({
      commit: () => {
        if (dirtyRef.current) {
          const raw = draftRef.current;
          const final = commitDraft(raw);
          dirtyRef.current = false;
          lastBlurCommittedRef.current = null;
          if (final == null) {
            draftRef.current = String(value);
          }
          if (focused) {
            setFocused(false);
          }
          return final != null && isEdit(final) ? final : null;
        }
        const blurCommitted = lastBlurCommittedRef.current;
        if (blurCommitted != null) {
          lastBlurCommittedRef.current = null;
          if (focused) {
            setFocused(false);
          }
          return blurCommitted;
        }
        if (focused) {
          setFocused(false);
        }
        return null;
      },
    }),
    [derived, displayValue, draft, focused, max, min, onChange, step, value],
  );

  const displayed = focused ? draft : (displayValue ?? formatValue?.(value) ?? String(value));

  return (
    <input
      type="text"
      inputMode="decimal"
      disabled={disabled}
      size={sizeAttr}
      style={
        fixedWidth
          ? undefined
          : {
              boxSizing: "content-box",
              width: `calc(${Math.max(displayed.length, 4)}ch + 2px)`,
            }
      }
      value={displayed}
      placeholder={placeholder}
      aria-label={ariaLabel}
      onFocus={(e) => {
        cancelBlurCommitRef.current = false;
        dirtyRef.current = false;
        lastBlurCommittedRef.current = null;
        const next = emptyOnFocus ? "" : String(value);
        draftRef.current = next;
        setDraft(next);
        setFocused(true);
        const target = e.currentTarget;
        requestAnimationFrame(() => {
          // select() on a blurred input steals focus in Chrome.
          if (document.activeElement === target) target.select();
        });
      }}
      onBlur={() => {
        if (cancelBlurCommitRef.current) {
          cancelBlurCommitRef.current = false;
          lastBlurCommittedRef.current = null;
        } else if (dirtyRef.current) {
          const final = commitDraft(draftRef.current);
          dirtyRef.current = false;
          if (final == null) {
            draftRef.current = String(value);
            lastBlurCommittedRef.current = null;
          } else {
            draftRef.current = String(final);
            // Bridge only if blur called onChange, or a stale pin survives Reset.
            lastBlurCommittedRef.current = isEdit(final) ? final : null;
          }
        }
        setFocused(false);
      }}
      onChange={(e) => {
        dirtyRef.current = true;
        lastBlurCommittedRef.current = null;
        const next = sanitizeNumeric(e.target.value, (min ?? 0) < 0);
        draftRef.current = next;
        setDraft(next);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          e.currentTarget.blur();
        } else if (e.key === "Escape") {
          cancelBlurCommitRef.current = true;
          dirtyRef.current = false;
          lastBlurCommittedRef.current = null;
          const next = emptyOnFocus ? "" : String(value);
          draftRef.current = next;
          setDraft(next);
          e.currentTarget.blur();
        }
      }}
      className={cn(className)}
    />
  );
});
