// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { HighlightResult } from "@streamdown/code";
import { useEffect, useState } from "react";
import { requestFullHighlight } from "./use-reasoning-highlight";

export type LineTokens = HighlightResult["tokens"];

export function useLineTokens(source: string, language: string | null): LineTokens | null {
  const [done, setDone] = useState<{ source: string; tokens: LineTokens } | null>(null);
  useEffect(() => {
    if (!language || !source.trim()) return;
    return (
      requestFullHighlight(source, language, (result) => {
        if (result) setDone({ source, tokens: result.tokens });
      }) ?? undefined
    );
  }, [source, language]);
  return done?.source === source ? done.tokens : null;
}
