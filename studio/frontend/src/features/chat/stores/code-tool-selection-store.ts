// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

/** The local tools the composer's Tools pill offers (#23368), in menu order. */
export const CODE_TOOL_NAMES = [
  "python",
  "terminal",
  "edit_file",
  "view_image",
] as const;

export type CodeToolName = (typeof CODE_TOOL_NAMES)[number];

/**
 * Per-tool allowlist for the Tools pill. Null means "no opinion": every tool
 * the pill enables runs, which is the pre-picker behavior. An explicit list
 * (possibly empty) is the user's per-session choice, persisted like the
 * Skills switch. Hosted `code_execution` is deliberately not selectable
 * here: it is a different trust boundary (the provider's sandbox, billed by
 * them), so the picker only narrows Unsloth's own local tools.
 */
interface CodeToolSelectionState {
  enabled: readonly CodeToolName[] | null;
  setEnabled: (enabled: readonly CodeToolName[] | null) => void;
  toggle: (tool: CodeToolName) => void;
}

export const useCodeToolSelectionStore = create<CodeToolSelectionState>()(
  persist(
    (set, get) => ({
      enabled: null,
      setEnabled: (enabled) => set({ enabled }),
      toggle: (tool) => {
        const current = get().enabled ?? CODE_TOOL_NAMES;
        const next = current.includes(tool)
          ? current.filter((name) => name !== tool)
          : [...current, tool];
        // Canonical order regardless of click order, so the stored list and
        // the menu ticks never disagree about ordering.
        set({
          enabled: CODE_TOOL_NAMES.filter((name) => next.includes(name)),
        });
      },
    }),
    { name: "unsloth_chat_code_tool_selection" },
  ),
);

/** Tools the pill may send this turn: the full set, narrowed by the picker. */
export function enabledCodeToolNames(
  enabled: readonly CodeToolName[] | null | undefined,
): readonly CodeToolName[] {
  return enabled ?? CODE_TOOL_NAMES;
}

export function isCodeToolEnabled(
  enabled: readonly CodeToolName[] | null | undefined,
  tool: CodeToolName,
): boolean {
  return enabledCodeToolNames(enabled).includes(tool);
}
