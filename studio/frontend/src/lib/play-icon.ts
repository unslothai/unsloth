// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createLucideIcon } from "lucide-react";

// Play (linear) from the Solar icon set, CC BY 4.0, its points drawn at 80% around the centre:
// the original nearly fills its box. Scaled points, not a transform, so the stroke stays the
// caller's width like every other icon. No fill, so `fill-current` callers get a solid triangle.
export const PlayIcon = createLucideIcon("play", [
  [
    "path",
    {
      d: "M4.32 6.4263L4.32 17.5737C4.32 19.421 6.3475 20.5888 7.9973 19.6916L18.2469 14.1179C19.9444 13.1948 19.9444 10.8052 18.2469 9.8821L7.9973 4.3084C6.3475 3.4112 4.32 4.5789 4.32 6.4263Z",
      key: "play",
    },
  ],
]);
