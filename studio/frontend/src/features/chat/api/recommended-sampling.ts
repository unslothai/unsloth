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

/** An unloaded model's own recommendation, through the same resolution a load uses. */
export async function readUnloadedRecommendedSampling(
  modelId: string,
  defaults: InferenceParams,
  qwenThinking: typeof resolveQwenThinkingParams,
  model: {
    reasoningEnabled: boolean;
    /** From its chat template; the thinking table applies only to a model that reasons. */
    supportsReasoning: boolean | null;
    variant?: string | null;
  },
  signal?: AbortSignal,
): Promise<Partial<InferenceParams>> {
  const query = new URLSearchParams({ model: modelId, recommended: "true" });
  if (model.variant) query.set("variant", model.variant);
  const res = await authFetch(`/api/inference/sampling-defaults?${query}`, { signal });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.recommendedFailed"),
      ),
    );
  }
  const inference = (await res.json()) as Record<string, unknown>;
  return {
    ...recommendedSampling(inference, defaults),
    ...(model.supportsReasoning === true
      ? qwenThinking(modelId, model.reasoningEnabled, model.variant)
      : null),
  };
}

/** Mid-switch, the status still names the outgoing model. */
export function statusServesModel(
  status: InferenceStatusResponse,
  modelId: string,
): boolean {
  return status.active_model === modelId || status.model_identifier === modelId;
}
