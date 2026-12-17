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

/** An unloaded model's own defaults: the status only describes the resident one. */
export async function readUnloadedRecommendedSampling(
  modelId: string,
  defaults: InferenceParams,
  qwenThinking: typeof resolveQwenThinkingParams,
  reasoningEnabled: boolean,
  signal?: AbortSignal,
): Promise<Partial<InferenceParams>> {
  const path = modelId.split("/").map(encodeURIComponent).join("/");
  const res = await authFetch(`/api/models/config/${path}`, { signal });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.recommendedFailed"),
      ),
    );
  }
  const body = (await res.json()) as { config?: { inference?: Record<string, unknown> } };
  return {
    ...recommendedSampling(body.config?.inference, defaults),
    ...qwenThinking(modelId, reasoningEnabled),
  };
}

/** Mid-switch, the status still names the outgoing model. */
export function statusServesModel(
  status: InferenceStatusResponse,
  modelId: string,
): boolean {
  return status.active_model === modelId || status.model_identifier === modelId;
}
