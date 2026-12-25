// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  clampReasoningEffortToLevels,
  reasoningIsOn,
} from "../provider-capabilities";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

/** The reasoning fields a completion would send: llama-server falls back to load-time
 *  --chat-template-kwargs only for omitted keys, so sending none misreports the mode. */
export function buildLocalTokenCountReasoning(
  state = useChatRuntimeStore.getState(),
): Record<string, unknown> {
  const {
    supportsReasoning,
    reasoningStyle,
    reasoningEnabled,
    reasoningEffort,
    reasoningEffortLevels,
    reasoningEffortDefault,
    supportsPreserveThinking,
    preserveThinking,
  } = state;
  // Same clamp the request build applies: a level the loaded template does not offer is dropped by the backend.
  const localReasoningEffort = clampReasoningEffortToLevels(
    reasoningEffort,
    reasoningEffortLevels,
    reasoningEffortDefault,
  );
  return {
    ...(supportsReasoning
      ? reasoningStyle === "enable_thinking_effort"
        ? reasoningEnabled
          ? { enable_thinking: true, reasoning_effort: localReasoningEffort }
          : { enable_thinking: false }
        : reasoningStyle === "reasoning_effort"
          ? reasoningIsOn(state)
            ? { reasoning_effort: localReasoningEffort }
            : {}
          : { enable_thinking: reasoningEnabled }
      : {}),
    ...(supportsPreserveThinking
      ? { preserve_thinking: preserveThinking }
      : {}),
  };
}
