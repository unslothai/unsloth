// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, useState } from "react";
import { Input } from "@/components/ui/input";

export function NumberInput({
  value,
  min,
  max,
  label,
  onSave,
  compact = false,
  className,
  title,
  unit,
  none,
  noneLabel,
}: {
  value: number;
  min: number;
  max: number;
  label: string;
  onSave: (value: number) => void;
  compact?: boolean;
  className?: string;
  title?: string;
  unit?: string;
  none?: number;
  noneLabel?: string;
}): ReactElement {
  const text = (number: number) => (number === none ? "" : String(number));
  const [draft, setDraft] = useState(text(value));
  const [shown, setShown] = useState(value);
  if (shown !== value) {
    setShown(value);
    setDraft(text(value));
  }
  const commit = () => {
    if (none !== undefined && draft.trim() === "") {
      if (value !== none) onSave(none);
      return;
    }
    const parsed = Math.round(Number(draft));
    if (draft.trim() === "" || !Number.isFinite(parsed)) {
      setDraft(text(value));
      return;
    }
    const clamped = Math.min(max, Math.max(min, parsed));
    setDraft(text(clamped));
    if (clamped !== value) onSave(clamped);
  };
  const input = (
    <Input
      type="number"
      inputMode="numeric"
      min={min}
      max={max}
      value={draft}
      placeholder={none === undefined ? undefined : noneLabel}
      aria-label={label}
      title={title}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") (event.target as HTMLInputElement).blur();
      }}
      className={`${compact ? "h-8" : "h-control"} w-24 tabular-nums ${className ?? ""}`}
    />
  );
  if (!unit || draft === "") return <span className="relative block">{input}</span>;
  return (
    <span className="relative block">
      {input}
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 start-[calc(0.875rem+1px)] flex items-center text-base tabular-nums md:text-sm"
      >
        <span className="invisible">{draft}</span>
        <span className="ms-1 text-muted-foreground">{unit}</span>
      </span>
    </span>
  );
}
