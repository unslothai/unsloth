// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { IconSvgElement } from "@hugeicons/react";

// Both fill the 24px box edge to edge like the globe beside them, so they read the same size.

/** Two ringed bullets with their lines: the Summary panel's toggle. */
export const SummaryIcon: IconSvgElement = [
  ["circle", { cx: "6", cy: "6.5", r: "3", stroke: "currentColor", strokeWidth: "1.5", key: "0" }],
  ["circle", { cx: "6", cy: "17.5", r: "3", stroke: "currentColor", strokeWidth: "1.5", key: "1" }],
  ["path", { d: "M12.5 6.5H21", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", key: "2" }],
  ["path", { d: "M12.5 17.5H21", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", key: "3" }],
];

/** Three centred lines, each shorter: the activity filter. */
export const FilterLinesIcon: IconSvgElement = [
  ["path", { d: "M3 5.5H21", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", key: "0" }],
  ["path", { d: "M6.5 12H17.5", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", key: "1" }],
  ["path", { d: "M10 18.5H14", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", key: "2" }],
];
