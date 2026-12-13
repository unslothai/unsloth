// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { PROJECT_COLORS, normalizeProjectColor } from "../utils/project-colors";

/**
 * Small preset palette + None. Colour is an accent only — the name/icon stay
 * the primary signal — so a curated row beats a full HSV picker in a dialog.
 */
export function ProjectColorPicker({
  value,
  onChange,
  label,
  noneLabel,
  disabled,
}: {
  value: string | null | undefined;
  onChange: (color: string | null) => void;
  label: string;
  noneLabel: string;
  disabled?: boolean;
}) {
  const current = normalizeProjectColor(value);
  return (
    <div
      className="flex items-center gap-2"
      role="radiogroup"
      aria-label={label}
    >
      <button
        type="button"
        role="radio"
        aria-checked={current === null}
        aria-label={noneLabel}
        title={noneLabel}
        disabled={disabled}
        onClick={() => onChange(null)}
        className={cn(
          "flex size-6 shrink-0 items-center justify-center rounded-full border border-border bg-background text-xs text-muted-foreground transition-shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50",
          current === null &&
            "ring-2 ring-ring ring-offset-1 ring-offset-background",
        )}
      >
        —
      </button>
      {PROJECT_COLORS.map((color) => (
        <button
          key={color}
          type="button"
          role="radio"
          aria-checked={current === color}
          aria-label={color}
          title={color.toUpperCase()}
          disabled={disabled}
          onClick={() => onChange(color)}
          style={{ backgroundColor: color }}
          className={cn(
            "size-6 shrink-0 rounded-full border border-black/10 transition-shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50 dark:border-white/15",
            current === color &&
              "ring-2 ring-ring ring-offset-1 ring-offset-background",
          )}
        />
      ))}
    </div>
  );
}
