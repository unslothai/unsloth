// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { hubTokenHeader } from "@/features/hub";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { TrainingConfigState } from "../types/config";
import { buildTrainingStartPayload } from "./mappers";

/** [token id, text, trained] */
export type PreviewToken = [number, string, boolean];

export type TokenPreviewSample = {
  tokens: PreviewToken[];
  /** Includes IDs past shown tokens. */
  input_ids: number[];
  num_tokens: number;
  num_trained: number;
  num_hidden: number;
  truncated_from: number | null;
  text: string;
};

export type TokenPreviewResponse = {
  samples: TokenPreviewSample[];
  masking: {
    applied: boolean;
    instruction_part?: string | null;
    response_part?: string | null;
    notes: string[];
  };
  final_format: string | null;
  alpaca_serialization?: "legacy" | "native" | null;
  vocab_size: number;
  example_text: string | null;
  max_row_tokens?: number | null;
  recommended_max_seq_length?: number | null;
};

type TokenPreviewArgs = {
  config: TrainingConfigState;
  hfToken: string | null;
  text?: string;
  /** Earlier preview's dataset format, so typed text is masked alike. */
  finalFormat?: string | null;
  alpacaSerialization?: TokenPreviewResponse["alpaca_serialization"];
  seed?: number;
  numSamples?: number;
  /** Measure the longest row over the pool and recommend a context covering it, capped by the model limit. */
  measurePool?: boolean;
  signal?: AbortSignal;
};

export async function fetchTokenPreview({
  config,
  hfToken,
  text,
  finalFormat,
  alpacaSerialization,
  seed = 0,
  numSamples = 3,
  measurePool = false,
  signal,
}: TokenPreviewArgs): Promise<TokenPreviewResponse> {
  const start = buildTrainingStartPayload(config, null);
  const datasetName =
    config.datasetSource === "huggingface"
      ? config.dataset
      : config.uploadedFile;
  const res = await authFetch("/api/train/token-preview", {
    method: "POST",
    signal,
    headers: {
      "Content-Type": "application/json",
      ...hubTokenHeader(hfToken),
    },
    body: JSON.stringify({
      model_name: start.model_name,
      model_type: config.modelType,
      model_format: start.model_format,
      model_local_path: start.model_local_path,
      model_known_cached: start.model_known_cached,
      load_in_4bit: start.load_in_4bit,
      dataset_name: datasetName || null,
      subset: start.subset,
      train_split: start.train_split,
      dataset_local_path: start.dataset_local_path,
      dataset_known_cached: start.dataset_known_cached,
      format_type: start.format_type,
      custom_format_mapping: start.custom_format_mapping ?? null,
      train_on_completions: start.train_on_completions,
      is_cpt: config.trainingMethod === "cpt",
      max_seq_length: start.max_seq_length,
      num_samples: numSamples,
      seed,
      text: text ?? null,
      final_format: finalFormat ?? null,
      alpaca_serialization: alpacaSerialization ?? null,
      measure_pool: measurePool,
    }),
  });
  if (!res.ok) {
    throw new Error(await readFastApiError(res));
  }
  return res.json();
}
