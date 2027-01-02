// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable no-restricted-imports -- the barrels import this hook back */
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
import { defaultOpenFor } from "@/features/chat/utils/display-visibility";
import { useEffect, useRef, useState } from "react";
import {
  resolveToolActivityOpen,
  startsNewToolRound,
} from "./tool-activity-open-state";
import { useTraceVisibility } from "./trace-expanded";

export function useToolActivityOpen(isRunning: boolean, hasText: boolean) {
  const visibility = useTraceVisibility(useChatPreferencesStore((state) => state.toolVisibility));
  const [state, setState] = useState(() => ({
    open: defaultOpenFor(visibility, isRunning),
    override: null as boolean | null,
  }));
  const previousVisibility = useRef(visibility);
  const previousRunning = useRef(isRunning);

  useEffect(() => {
    const previous = previousVisibility.current;
    previousVisibility.current = visibility;
    const startedNewRound = startsNewToolRound(isRunning, previousRunning.current);
    previousRunning.current = isRunning;
    setState((current) => {
      const override =
        previous === visibility && !startedNewRound ? current.override : null;
      return {
        override,
        open: resolveToolActivityOpen({
          currentOpen: current.open,
          visibility,
          previousVisibility: previous,
          isRunning,
          hasText,
          override,
          startedNewRound,
        }),
      };
    });
  }, [isRunning, hasText, visibility]);

  return [
    state.open,
    (open: boolean) => setState({ open, override: open }),
  ] as const;
}
