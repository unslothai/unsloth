// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  GENERATIVE_UI_TOOL_NAME,
  generativeUiEnabled,
  generativeUiModeInstructionFor,
} from "@/features/generative-ui";
import { useChatPreferencesStore } from "../stores/chat-preferences-store";

/**
 * Request-side helpers. Kept in the chat feature so the generative-ui entry that
 * the thread imports never pulls the chat barrel back in (circular import).
 */
export function generativeUiIsEnabled(): boolean {
  return generativeUiEnabled(useChatPreferencesStore.getState().generativeUi);
}

export function generativeUiToolSchemaNames(): string[] {
  return generativeUiIsEnabled() ? [GENERATIVE_UI_TOOL_NAME] : [];
}

/** A few sentences next to the user's own system prompt; the guide lives in the tool. */
export function generativeUiModeInstruction(): string {
  return generativeUiModeInstructionFor(
    useChatPreferencesStore.getState().generativeUi,
  );
}
