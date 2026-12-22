// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { IconSvgElement } from "@hugeicons/react";
import { createLucideIcon } from "lucide-react";

const PLAY_PATH =
  "M5.32 6.4263L5.32 17.5737C5.32 19.421 7.3475 20.5888 8.9973 19.6916L19.2469 14.1179C20.9444 13.1948 20.9444 10.8052 19.2469 9.8821L8.9973 4.3084C7.3475 3.4112 5.32 4.5789 5.32 6.4263Z";

// Play (linear) from the Solar icon set, CC BY 4.0, its points drawn at 80% (the original nearly
// fills its box) and 1 unit right of centre: a triangle's weight sits on its flat side, so a
// box-centred one looks left of centre (Lucide's play is offset the same way). Scaled points, not a
// transform, so the stroke stays the caller's width. No fill, so `fill-current` gives a solid one.
export const PlayIcon = createLucideIcon("play", [
  [
    "path",
    {
      d: PLAY_PATH,
      key: "play",
    },
  ],
]);

/** The same play for lists that draw every icon with HugeiconsIcon. */
export const PlayGlyph: IconSvgElement = [
  [
    "path",
    {
      d: PLAY_PATH,
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
];
