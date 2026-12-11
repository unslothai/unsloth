// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createLucideIcon } from "lucide-react";

// Play (linear) from the Solar icon set, CC BY 4.0.
// No fill on the path, so `fill-current` callers still get a solid triangle.
// The glyph nearly fills its box, so it is drawn at 80% around the centre to sit at the size of
// the icons beside it; the stroke keeps the caller's width.
export const PlayIcon = createLucideIcon("play", [
  [
    "path",
    {
      d: "M3 5.0329L3 18.9671C3 21.2763 5.53435 22.736 7.59662 21.6145L20.4086 14.6474C22.5305 13.4935 22.5305 10.5065 20.4086 9.35258L7.59661 2.38548C5.53435 1.26402 3 2.72368 3 5.0329Z",
      transform: "translate(12 12) scale(0.8) translate(-12.6 -12)",
      vectorEffect: "non-scaling-stroke",
      key: "play",
    },
  ],
]);
