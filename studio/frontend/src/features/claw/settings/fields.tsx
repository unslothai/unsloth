// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A control the Settings and Jobs tabs share (kept apart from settings-ui, which Jobs does not use). */

import { type ReactElement, useState } from "react";
import { Input } from "@/components/ui/input";

/** A number saved when it is left or entered, kept within its range. */
export function NumberInput({
  value,
  min,
  max,
  label,
  onSave,
  compact = false,
}: {
  value: number;
  min: number;
  max: number;
  label: string;
  onSave: (value: number) => void;
  /** The Jobs tab's shorter box. */
  compact?: boolean;
}): ReactElement {
  const [draft, setDraft] = useState(String(value));
  // A saved value (here or from another tab) replaces the draft.
  const [shown, setShown] = useState(value);
  if (shown !== value) {
    setShown(value);
    setDraft(String(value));
  }
  const commit = () => {
    const parsed = Math.round(Number(draft));
    if (!Number.isFinite(parsed)) {
      setDraft(String(value));
      return;
    }
    const clamped = Math.min(max, Math.max(min, parsed));
    setDraft(String(clamped));
    if (clamped !== value) onSave(clamped);
  };
  return (
    <Input
      type="number"
      inputMode="numeric"
      min={min}
      max={max}
      value={draft}
      aria-label={label}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") (event.target as HTMLInputElement).blur();
      }}
      className={`${compact ? "h-8" : "h-9"} w-20 rounded-full text-center tabular-nums`}
    />
  );
}
