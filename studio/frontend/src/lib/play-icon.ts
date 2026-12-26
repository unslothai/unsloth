// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { IconSvgElement } from "@hugeicons/react";
import { createLucideIcon } from "lucide-react";

const PLAY_PATH =
  "M5.32 6.4263L5.32 17.5737C5.32 19.421 7.3475 20.5888 8.9973 19.6916L19.2469 14.1179C20.9444 13.1948 20.9444 10.8052 19.2469 9.8821L8.9973 4.3084C7.3475 3.4112 5.32 4.5789 5.32 6.4263Z";

// Play (linear) from the Solar icon set, CC BY 4.0
export const PlayIcon = createLucideIcon("play", [
  [
    "path",
    {
      d: PLAY_PATH,
      key: "play",
    },
  ],
]);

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
