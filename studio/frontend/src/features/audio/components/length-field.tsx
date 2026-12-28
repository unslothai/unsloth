// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useState } from "react";

import { Slider } from "@/components/ui/slider";
import { parseLength } from "../music/length";
import { formatSeconds } from "./waveform-peaks";

export function LengthField({
  value,
  usual,
  note,
  disabled,
  onChange,
}: {
  value: number;
  usual: number;
  note: string | null;
  disabled: boolean;
  onChange: (seconds: number) => void;
}) {
  const [typed, setTyped] = useState<string | null>(null);
  const keep = () => {
    const seconds = typed === null ? null : parseLength(typed);
    if (seconds !== null) onChange(seconds);
    setTyped(null);
  };
  return (
    <div className="grid gap-3">
      <div className="flex items-center justify-between gap-3">
        <span className="text-ui-14 font-medium">Length</span>
        <input
          type="text"
          aria-label="Length in minutes and seconds"
          value={typed ?? formatSeconds(value)}
          disabled={disabled}
          onFocus={(event) => event.target.select()}
          onChange={(event) => setTyped(event.target.value)}
          onBlur={keep}
          onKeyDown={(event) => {
            if (event.key === "Enter") keep();
          }}
          className="h-8 w-20 rounded-full bg-wash-6 px-3 text-center text-ui-14 tabular-nums outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
        />
      </div>
      <Slider
        aria-label="Length"
        min={1}
        max={Math.max(usual, Math.ceil(value))}
        step={1}
        value={[value]}
        disabled={disabled}
        onValueChange={([seconds]) => {
          setTyped(null);
          onChange(seconds);
        }}
      />
      <p role="status" className="text-pretty text-ui-13 leading-snug text-muted-foreground empty:hidden">
        {note}
      </p>
    </div>
  );
}
