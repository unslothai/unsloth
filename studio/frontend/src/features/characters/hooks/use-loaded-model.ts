// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getInferenceStatus } from "@/features/chat/api/chat-api";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useEffect, useState } from "react";

/** The loaded model's id; read from the server when Chat has not loaded it into the store yet (a page opened directly). */
export function useLoadedModel(): string | null {
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const [served, setServed] = useState<string | null>(null);
  useEffect(() => {
    if (checkpoint) return;
    const controller = new AbortController();
    getInferenceStatus(controller.signal)
      .then((status) => setServed(status.active_model ?? null))
      .catch(() => undefined);
    return () => controller.abort();
  }, [checkpoint]);
  return checkpoint || served;
}
