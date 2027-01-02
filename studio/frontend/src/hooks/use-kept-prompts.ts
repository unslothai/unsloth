// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import { accountTransitionPending, BROWSER_ACCOUNT_KEY, sameBrowserAccount } from "@/lib/account-transition";
import { saveLastPrompt } from "@/lib/last-prompt";

/** Saves what was typed for `readLastPrompt(prefix + id)`. Text that Ideas is still `writing` is not kept. */
export function useKeptPrompts(
  prefix: string,
  prompts: Readonly<Record<string, string>>,
  writing = false,
): void {
  const latest = useRef(prompts);
  const kept = useRef(prompts);
  const [account] = useState(() => localStorage.getItem(BROWSER_ACCOUNT_KEY));
  const save = useCallback(() => {
    // The switch has cleared the drafts; this text belongs to the account before it.
    if (accountTransitionPending() || !sameBrowserAccount(account)) return;
    for (const [id, text] of Object.entries(latest.current)) {
      // Only changes: an untouched tab must not replace what another one saved.
      if (text !== kept.current[id]) saveLastPrompt(prefix + id, text);
    }
    kept.current = latest.current;
  }, [account, prefix]);

  useEffect(() => {
    if (writing) return save();
    latest.current = prompts;
    const timer = window.setTimeout(save, 400);
    return () => window.clearTimeout(timer);
  }, [prompts, save, writing]);

  useEffect(() => {
    window.addEventListener("pagehide", save);
    return () => {
      window.removeEventListener("pagehide", save);
      save();
    };
  }, [save]);
}
