// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect } from "react";
import { getInferenceStatus } from "../api/chat-api";
import { watchGpuMemory } from "../lib/gpu-memory-notice";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

export function useGpuMemoryNotice(): void {
  const t = useT();

  useEffect(
    () =>
      watchGpuMemory(
        useChatRuntimeStore,
        () => getInferenceStatus(),
        () =>
          toast.warning(t("gpuMemoryNotice.title"), {
            id: "gpu-memory-squeezed",
            description: t("gpuMemoryNotice.description"),
            duration: 20_000,
            closeButton: true,
          }),
      ),
    [t],
  );
}
