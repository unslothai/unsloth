// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createLucideIcon } from "lucide-react";

// "play" from coolicons v4 by Kryston Schwarze, CC BY 4.0 (https://github.com/krystonschwarze/coolicons).
// No fill on the path, so `fill-current` callers still get a solid triangle.
export const PlayIcon = createLucideIcon("play", [
  [
    "path",
    {
      d: "M5 17.334V6.667c0-.88 0-1.32.185-1.58a1 1 0 0 1 .687-.412c.317-.04.705.166 1.48.58l10 5.333l.004.002c.857.457 1.286.686 1.427.99c.122.266.122.573 0 .839c-.141.305-.571.535-1.43.993l-10 5.333c-.777.414-1.164.62-1.48.58a1 1 0 0 1-.688-.412C5 18.653 5 18.213 5 17.333",
      key: "play",
    },
  ],
]);
