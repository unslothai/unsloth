// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect } from "react";
import { getInferenceStatus } from "../api/chat-api";
import { isExternalModelId } from "../external-providers";
import {
  type SqueezeCause,
  reloadsTheSlowModel,
  watchGpuMemory,
} from "../lib/gpu-memory-notice";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

const DESCRIPTIONS = {
  other: "gpuMemoryNotice.description",
  own: "gpuMemoryNotice.ownDescription",
  left_over: "gpuMemoryNotice.reloadDescription",
} as const satisfies Record<SqueezeCause, string>;

let reloadModel: (() => void) | null = null;

/** The chat page owns the reload; the notice shows on every page. */
export function provideModelReload(reload: () => void): () => void {
  reloadModel = reload;
  return () => {
    if (reloadModel === reload) reloadModel = null;
  };
}

function canReload(): boolean {
  const { params, ...state } = useChatRuntimeStore.getState();
  return (
    reloadModel !== null &&
    reloadsTheSlowModel({
      ...state,
      checkpoint: params.checkpoint,
      isExternalModel: isExternalModelId(params.checkpoint),
    })
  );
}

export function useGpuMemoryNotice(): void {
  const t = useT();

  useEffect(
    () =>
      watchGpuMemory(
        useChatRuntimeStore,
        () => getInferenceStatus(),
        (cause) =>
          toast.warning(t("gpuMemoryNotice.title"), {
            id: "gpu-memory-squeezed",
            description: t(DESCRIPTIONS[cause]),
            duration: 20_000,
            closeButton: true,
            action:
              cause === "left_over" && canReload()
                ? {
                    label: t("modelConfigPage.actions.reloadModel"),
                    onClick: () => {
                      if (canReload()) reloadModel?.();
                    },
                  }
                : undefined,
          }),
      ),
    [t],
  );
}
