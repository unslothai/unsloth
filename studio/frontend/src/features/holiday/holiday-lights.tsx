// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { memo } from "react";

// Red and green with a little gold, from the Drive ornaments.
const COLORS = [
  "#d93a2b",
  "#3ec95a",
  "#ffcc00",
  "#d93a2b",
  "#3ec95a",
  "#f0b020",
];
const COUNT = 9;
// viewBox units; the svg spans the logo lockup's width and keeps this aspect ratio, so the
// string grows and shrinks with the UI font scale like the wordmark does.
const WIDTH = 180;
const TOP = 1.5;
const SAG = 3.5;
const HEIGHT = 15;

const span = WIDTH / COUNT;
const WIRE = Array.from(
  { length: COUNT },
  (_, i) => ` Q${(i + 0.5) * span} ${TOP + SAG * 2} ${(i + 1) * span} ${TOP}`,
).join("");

/**
 * A mini string of lights hung under the "unsloth" lockup, from the logo to the beta badge.
 * Christmas only, on by default. Static SVG: the twinkle is a CSS opacity animation on each
 * bulb's glow, which the compositor runs without layout.
 */
export const HolidayLights = memo(function HolidayLights() {
  return (
    <svg
      aria-hidden="true"
      data-testid="holiday-lights"
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      className="holiday-lights pointer-events-none absolute top-full left-0 h-auto w-full overflow-visible"
    >
      <path
        d={`M0 ${TOP}${WIRE}`}
        fill="none"
        stroke="currentColor"
        strokeOpacity="0.55"
        strokeWidth="0.9"
      />
      {Array.from({ length: COUNT }, (_, i) => {
        const color = COLORS[i % COLORS.length];
        return (
          <g
            // biome-ignore lint/suspicious/noArrayIndexKey: a fixed list that never reorders.
            key={i}
            transform={`translate(${(i + 0.5) * span} ${TOP + SAG - 0.1})`}
          >
            <circle
              className="holiday-bulb-glow"
              r="5"
              cy="4.5"
              fill={color}
              style={{ animationDelay: `-${((i * 0.53) % 1.6).toFixed(2)}s` }}
            />
            <rect
              x="-1.1"
              y="-0.6"
              width="2.2"
              height="2.2"
              rx="0.5"
              fill="#555"
            />
            <ellipse cy="4.6" rx="1.9" ry="2.9" fill={color} />
            <ellipse
              cx="-0.6"
              cy="3.8"
              rx="0.5"
              ry="1"
              fill="#fff"
              opacity="0.6"
            />
          </g>
        );
      })}
    </svg>
  );
});
