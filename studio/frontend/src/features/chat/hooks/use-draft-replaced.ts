// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLayoutEffect, useRef } from "react";
import { isCarriedDraftChat } from "../utils/draft-project-pick";

export interface ComposerDraftOwner {
  thread: string;
  nonce: string | null;
  temporary: boolean;
  empty: boolean;
}

/** Runs when a new chat's unsent draft gives way to another; New chat again can reuse its thread. */
export function useDraftReplaced(
  { thread, nonce, temporary, empty }: ComposerDraftOwner,
  onReplaced: () => void,
): void {
  const shown = useRef({ thread, nonce, temporary, empty });
  useLayoutEffect(() => {
    const was = shown.current;
    shown.current = { thread, nonce, temporary, empty };
    if (!was.empty) return;
    const reopened = nonce !== null && nonce !== was.nonce;
    if (reopened && isCarriedDraftChat(`single:${nonce}`)) return;
    if (reopened || thread !== was.thread || temporary !== was.temporary) onReplaced();
  }, [thread, nonce, temporary, empty, onReplaced]);
}
