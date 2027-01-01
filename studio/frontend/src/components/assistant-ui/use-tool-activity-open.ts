// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- the feature barrel imports consumers of this hook
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
// eslint-disable-next-line no-restricted-imports -- this file is in the startup cycle; the chat barrel closes it.
import { defaultOpenFor } from "@/features/chat/utils/display-visibility";
import { useEffect, useRef, useState } from "react";
import {
  carryIntentOver,
  forgetToolIntent,
  isReplacedWork,
  recallToolIntent,
  rememberToolIntent,
  resolveToolActivityOpen,
} from "./tool-activity-open-state";

export function useToolActivityOpen(
  isRunning: boolean,
  hasText: boolean,
  intentKey?: string,
) {
  const visibility = useChatPreferencesStore((state) => state.toolVisibility);
  const [state, setState] = useState(() => ({
    open: defaultOpenFor(visibility, isRunning),
    override: recallToolIntent(intentKey) as boolean | null,
  }));
  const previousVisibility = useRef(visibility);
  const previousIntent = useRef(intentKey);
  const stateRef = useRef(state);
  stateRef.current = state;

  useEffect(() => {
    const previous = previousVisibility.current;
    previousVisibility.current = visibility;
    // The work being replaced (regenerate/retry/restore) invalidates hand-set state;
    // activity flips (a new call appending, a call finishing) must not discard it.
    const intentChanged = isReplacedWork(previousIntent.current, intentKey);
    if (!intentChanged) {
      carryIntentOver(previousIntent.current, intentKey);
    } else if (previousIntent.current !== undefined) {
      // Replaced work: drop the old work's entry here too; the root's vestigial
      // uncontrolled sync is not a guaranteed forgetter for controlled cards.
      forgetToolIntent(previousIntent.current);
    }
    previousIntent.current = intentKey;
    // Read the latest state through the ref so the updater below stays pure.
    const current = stateRef.current;
    const override =
      previous === visibility && !intentChanged ? current.override : null;
    if (current.override !== null && override === null) {
      // Setting change or replaced work: forget the stored intent too.
      forgetToolIntent(intentKey);
    }
    setState({
      override,
      open: resolveToolActivityOpen({
        currentOpen: current.open,
        visibility,
        previousVisibility: previous,
        isRunning,
        hasText,
        override,
        intentChanged,
      }),
    });
  }, [isRunning, hasText, visibility, intentKey]);

  return [
    state.open,
    (open: boolean) => {
      rememberToolIntent(intentKey, open);
      setState({ open, override: open });
    },
  ] as const;
}
