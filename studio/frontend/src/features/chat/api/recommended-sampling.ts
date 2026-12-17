// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { authFetch } from "@/features/auth";
import { translate } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { recommendedSampling } from "../lib/sampling-memory";
import type { InferenceStatusResponse } from "../types/api";
import type { InferenceParams } from "../types/runtime";
import type { resolveQwenThinkingParams } from "../utils/qwen-sampling-table";

/** The model's own sampling, as its load recommends it: the reader Chat's sampling footer inlines. */
export async function readRecommendedSampling(
  modelId: string,
  defaults: InferenceParams,
  qwenThinking: typeof resolveQwenThinkingParams,
): Promise<{
  status: InferenceStatusResponse;
  recommendFor: (reasoningEnabled: boolean) => Partial<InferenceParams>;
}> {
  const res = await authFetch(
    `/api/inference/status?${new URLSearchParams({ model: modelId })}`,
  );
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.recommendedFailed"),
      ),
    );
  }
  const status = (await res.json()) as InferenceStatusResponse;
  const base = recommendedSampling(
    status.inference as Record<string, unknown> | undefined,
    defaults,
  );
  // Qwen3's recommendation depends on the thinking mode, layered on as the load paths do.
  const recommendFor = (reasoningEnabled: boolean) => {
    const qwen = status.supports_reasoning
      ? qwenThinking(
          modelId,
          status.reasoning_always_on === true || reasoningEnabled,
          status.gguf_variant,
        )
      : null;
    return { ...base, ...qwen };
  };
  return { status, recommendFor };
}

/** Whether `status` describes `modelId` as the loaded model (mid-switch it still names the outgoing one). */
export function statusServesModel(
  status: InferenceStatusResponse,
  modelId: string,
): boolean {
  return status.active_model === modelId || status.model_identifier === modelId;
}
