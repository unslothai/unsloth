// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo } from "react";
import { useShallow } from "zustand/react/shallow";
import { tryAdoptServerActiveModel } from "../lib/apply-inference-status-to-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { type ModelThinking, modelThinking } from "../thinking-levels";

/** The loaded model's id and thinking; null when nothing is loaded. Follows loads and unloads. */
export function useLoadedThinking():
  | (ModelThinking & { model: string })
  | null {
  const caps = useChatRuntimeStore(
    useShallow((s) => ({
      model: s.params.checkpoint,
      loading: s.modelLoading,
      supportsReasoning: s.supportsReasoning,
      reasoningAlwaysOn: s.reasoningAlwaysOn,
      reasoningStyle: s.reasoningStyle,
      reasoningEffortLevels: s.reasoningEffortLevels,
    })),
  );
  // A page opened directly has not met the served model yet; Chat adopts it the same way.
  useEffect(() => {
    if (!caps.model) tryAdoptServerActiveModel().catch(() => undefined);
  }, [caps.model]);
  return useMemo(
    () =>
      caps.model && !caps.loading
        ? { model: caps.model, ...modelThinking(caps) }
        : null,
    [caps],
  );
}
