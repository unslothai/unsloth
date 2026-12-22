// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { preprocessLaTeX } from "@/lib/latex";
import { createMathPlugin } from "@streamdown/math";

/** Reads `$x$` as maths; `withDollarMath` keeps prices and shell variables out of it. */
export const dollarMath = createMathPlugin({ singleDollarTextMath: true });

export const withDollarMath = (markdown: string): string => preprocessLaTeX(markdown);
