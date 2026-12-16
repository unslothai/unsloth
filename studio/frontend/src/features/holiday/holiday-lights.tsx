// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { memo } from "react";

// The Drive ornaments' colours.
const BULBS = [
  "#d93a2b",
  "#ffcc00",
  "#e545a8",
  "#3a9fe8",
  "#3ec95a",
  "#f0b020",
  "#d93a2b",
];
const WIDTH = 240;
const TOP = 6;
const SAG = 10;
const HEIGHT = TOP + SAG + 22;

const span = WIDTH / BULBS.length;
const WIRE = BULBS.reduce(
  (d, _, i) =>
    `${d} Q${(i + 0.5) * span} ${TOP + SAG * 2} ${(i + 1) * span} ${TOP}`,
  `M0 ${TOP}`,
);

/**
 * A string of lights under the sidebar header, Christmas only and off by default. Static SVG:
 * the twinkle is a CSS opacity animation on the glow, which the compositor runs without layout.
 */
export const HolidayLights = memo(function HolidayLights() {
  return (
    <svg
      aria-hidden="true"
      data-testid="holiday-lights"
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      width={WIDTH}
      height={HEIGHT}
      className="holiday-lights pointer-events-none absolute top-full left-1/2 z-[1] -translate-x-1/2"
    >
      <path
        d={WIRE}
        fill="none"
        stroke="currentColor"
        strokeOpacity="0.55"
        strokeWidth="1.4"
      />
      {BULBS.map((color, i) => (
        <g
          // biome-ignore lint/suspicious/noArrayIndexKey: a fixed list that never reorders.
          key={i}
          transform={`translate(${(i + 0.5) * span} ${TOP + SAG})`}
        >
          <circle
            className="holiday-bulb-glow"
            r="10"
            cy="9"
            fill={color}
            style={{ animationDelay: `-${((i * 0.53) % 1.6).toFixed(2)}s` }}
          />
          <rect x="-2.5" y="-1" width="5" height="5" rx="1" fill="#3b3b3b" />
          <ellipse cy="10" rx="4.2" ry="6.2" fill={color} />
          <ellipse
            cx="-1.4"
            cy="8"
            rx="1.2"
            ry="2.2"
            fill="#fff"
            opacity=".6"
          />
        </g>
      ))}
    </svg>
  );
});
