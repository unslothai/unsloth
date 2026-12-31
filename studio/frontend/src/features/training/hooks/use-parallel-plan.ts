// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { getCachedSystemInfo } from "@/hooks/use-system";
import {
  buildTrainingStartPayload,
  offloadPayload,
  trainingGpuIndices,
} from "../api/mappers";
import {
  fetchParallelCapabilities,
  fetchParallelPlan,
} from "../api/parallel-plan-api";
import {
  offloadForLayout,
  parallelRequestFields,
  showsGpuSection,
} from "../lib/parallel-plan";
import { loraTargetModules } from "../lib/training-methods";
import { useTrainingConfigStore } from "../stores/training-config-store";
import { useTrainingParallelStore } from "../stores/training-parallel-store";
import type { ParallelOverride } from "../types/parallel";

const PLAN_DEBOUNCE_MS = 400;

/** Only the /start fields the planner reads. */
const PLAN_FIELDS = [
  "model_name",
  // A GGUF selection: the backend sizes the GGUF /start would train.
  "model_format",
  "model_local_path",
  "training_type",
  "load_in_4bit",
  "batch_size",
  "max_seq_length",
  "lora_r",
  "target_modules",
  "gradient_checkpointing",
  "optim",
  "offload_layers",
  "packing",
  "is_dataset_image",
  "is_dataset_audio",
] as const;

export function buildParallelPlanRequest(
  override: ParallelOverride,
): Record<string, unknown> | null {
  const config = useTrainingConfigStore.getState();
  if (!config.selectedModel) return null;
  const payload = buildTrainingStartPayload(config, null) as unknown as Record<
    string,
    unknown
  >;
  const { capabilities } = useTrainingParallelStore.getState();
  const request: Record<string, unknown> = {};
  for (const field of PLAN_FIELDS) request[field] = payload[field];
  if (config.trainingMethod === "grpo") request.use_vllm = config.grpo.useVllm;
  const fields = parallelRequestFields(override, capabilities);
  request.offload_layers = offloadForLayout(
    request.offload_layers as number | "auto",
    fields,
    capabilities,
  );
  const { offload_vram_gb, offload_vram_gb_per_device } = offloadPayload(
    config,
    trainingGpuIndices(getCachedSystemInfo()?.gpu),
  );
  return {
    ...request,
    offload_vram_gb,
    offload_vram_gb_per_device,
    ...fields,
  };
}

export function useParallelPlan(systemGpuCount: number): void {
  const multiGpu = showsGpuSection(systemGpuCount);
  const planKey = useTrainingConfigStore((s) =>
    s.selectedModel
      ? JSON.stringify([
          s.selectedModel,
          s.trainingMethod,
          s.preference.method,
          s.grpo.useVllm,
          s.batchSize,
          s.contextLength,
          s.loraRank,
          loraTargetModules(s, false),
          s.gradientCheckpointing,
          s.optimizerType,
          s.offloadLayers,
          s.offloadVramGb,
          s.offloadVramGbPerDevice,
          s.packing,
          s.isDatasetImage,
          s.isDatasetAudio,
          s.modelType,
          s.modelFormat,
          s.modelKnownCached,
          s.modelLocalPath,
        ])
      : null,
  );
  const override = useTrainingParallelStore((s) => s.override);
  const capabilities = useTrainingParallelStore((s) => s.capabilities);

  useEffect(() => {
    if (!multiGpu) return;
    const controller = new AbortController();
    const store = useTrainingParallelStore.getState();
    if (store.capabilitiesStatus !== "ready")
      store.setCapabilities("loading", null);
    fetchParallelCapabilities(controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return;
        const s = useTrainingParallelStore.getState();
        if (result.kind === "ok") s.setCapabilities("ready", result.value);
        else s.setCapabilities(result.kind, null);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          useTrainingParallelStore.getState().setCapabilities("error", null);
        }
      });
    return () => controller.abort();
  }, [multiGpu]);

  const ready =
    multiGpu &&
    capabilities !== null &&
    showsGpuSection(capabilities.gpus.length);
  useEffect(() => {
    const store = useTrainingParallelStore.getState();
    const request =
      ready && planKey !== null ? buildParallelPlanRequest(override) : null;
    if (!request) {
      store.clearPlan();
      return;
    }
    // Set before the debounce: the shown plan is stale until this key is answered.
    const requestKey = JSON.stringify(request);
    store.setWantedPlanKey(requestKey);
    const controller = new AbortController();
    const timer = setTimeout(() => {
      store.setPlanLoading();
      fetchParallelPlan(request, controller.signal)
        .then((result) => {
          if (controller.signal.aborted) return;
          const s = useTrainingParallelStore.getState();
          if (result.kind === "ok") s.setPlan(result.value, requestKey);
          else if (result.kind === "unsupported")
            s.setPlanUnavailable("unsupported");
          else s.setPlanUnavailable("error", result.message);
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted) return;
          useTrainingParallelStore
            .getState()
            .setPlanUnavailable(
              "error",
              error instanceof Error ? error.message : String(error),
            );
        });
    }, PLAN_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [ready, planKey, override]);
}
