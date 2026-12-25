// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type CSSProperties, useState } from "react";

/** The source and the result in one frame, split by a line that drags. */
export function CompareSlider({
  before,
  after,
  width,
  height,
  beforeLabel = "Before",
  afterLabel = "After",
}: {
  before: string;
  after: string;
  width: number;
  height: number;
  beforeLabel?: string;
  afterLabel?: string;
}) {
  const [at, setAt] = useState(50);
  const label =
    "pointer-events-none absolute top-3 rounded-full bg-black/60 px-2.5 py-1 text-ui-11 font-medium text-white";
  return (
    <div
      data-testid="images-compare"
      className="relative max-h-full max-w-full has-[input:focus-visible]:ring-2 has-[input:focus-visible]:ring-ring"
      style={
        {
          aspectRatio: `${width} / ${height}`,
          width,
          "--at": `${at}%`,
        } as CSSProperties
      }
    >
      <img
        src={after}
        alt={afterLabel}
        draggable={false}
        className="absolute inset-0 size-full object-contain"
      />
      <img
        src={before}
        alt={beforeLabel}
        draggable={false}
        className="absolute inset-0 size-full bg-background object-contain [clip-path:inset(0_calc(100%-var(--at))_0_0)]"
      />
      <span className={`${label} left-3`}>{beforeLabel}</span>
      <span className={`${label} right-3`}>{afterLabel}</span>
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 left-[var(--at)] w-0.5 -translate-x-1/2 bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.25)]"
      >
        <span className="absolute left-1/2 top-1/2 size-8 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white shadow-lg" />
      </span>
      <input
        type="range"
        min={0}
        max={100}
        value={at}
        aria-label={`${beforeLabel} and ${afterLabel}`}
        onChange={(event) => setAt(Number(event.target.value))}
        className="absolute inset-0 size-full cursor-ew-resize opacity-0"
      />
    </div>
  );
}
