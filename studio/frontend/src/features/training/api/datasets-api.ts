// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { hubTokenHeader } from "@/features/hub/lib/hub-token-header";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type {
  CheckFormatResponse,
  UploadDatasetResponse,
} from "../types/datasets";

type CheckDatasetFormatArgs = {
  datasetName: string;
  hfToken: string | null;
  subset?: string | null;
  split?: string | null;
  isVlm?: boolean;
  preferLocalCache?: boolean;
  localPath?: string | null;
  signal?: AbortSignal;
};

export class DatasetFormatError extends Error {
  readonly errorCode: string | null;
  readonly status: number;

  constructor(
    message: string,
    status: number,
    errorCode: string | null = null,
  ) {
    super(message);
    this.name = "DatasetFormatError";
    this.status = status;
    this.errorCode = errorCode;
  }
}

async function readDatasetFormatError(
  response: Response,
): Promise<DatasetFormatError> {
  const fallbackResponse = response.clone();
  try {
    const payload = (await response.json()) as { detail?: unknown };
    const detail = payload.detail;
    if (detail && typeof detail === "object" && !Array.isArray(detail)) {
      const structured = detail as { code?: unknown; message?: unknown };
      if (typeof structured.message === "string" && structured.message) {
        return new DatasetFormatError(
          structured.message,
          response.status,
          typeof structured.code === "string" ? structured.code : null,
        );
      }
    }
  } catch {
    return new DatasetFormatError(
      await readFastApiError(fallbackResponse),
      response.status,
    );
  }
  return new DatasetFormatError(
    await readFastApiError(fallbackResponse),
    response.status,
  );
}

export async function checkDatasetFormat({
  datasetName,
  hfToken,
  subset,
  split,
  isVlm,
  preferLocalCache,
  localPath,
  signal,
}: CheckDatasetFormatArgs): Promise<CheckFormatResponse> {
  const res = await authFetch("/api/hub/datasets/check-format", {
    method: "POST",
    signal,
    headers: {
      "Content-Type": "application/json",
      ...hubTokenHeader(hfToken),
    },
    body: JSON.stringify({
      dataset_name: datasetName,
      subset: subset || undefined,
      train_split: split || "train",
      is_vlm: !!isVlm,
      prefer_local_cache: !!preferLocalCache,
      local_path: localPath || undefined,
    }),
  });

  if (!res.ok) {
    throw await readDatasetFormatError(res);
  }

  return res.json();
}

export type DatasetImportOptions = {
  jsonColumns?: boolean;
  csvDelimiter?: "," | ";";
};

function appendImportOptions(form: FormData, options: DatasetImportOptions) {
  if (options.jsonColumns) form.append("json_columns", "true");
  if (options.csvDelimiter === ";") form.append("csv_delimiter", ";");
}

export function uploadTrainingDataset(
  file: File,
  options: DatasetImportOptions = {},
): Promise<UploadDatasetResponse> {
  const form = new FormData();
  form.append("file", file);
  appendImportOptions(form, options);

  return uploadTrainingDatasetForm(form);
}

/** Adds a file or folder of this computer by its path; nothing is uploaded. */
export async function linkTrainingDataset(
  path: string,
  options: DatasetImportOptions = {},
): Promise<UploadDatasetResponse> {
  const res = await authFetch("/api/hub/datasets/local/link", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      path,
      json_columns: options.jsonColumns ?? false,
      csv_delimiter: options.csvDelimiter ?? ",",
    }),
  });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "The dataset could not be added"),
    );
  }
  return res.json();
}

/** A page is never told where a dropped file lies: Studio looks in the usual folders. */
export async function findTrainingDataset(file: File): Promise<string | null> {
  const res = await authFetch("/api/hub/datasets/local/find", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: file.name,
      size: file.size,
      modified_ms: file.lastModified,
    }),
  });
  return res.ok ? ((await res.json()) as { path: string | null }).path : null;
}

export function uploadNativeTrainingDataset(
  nativePathLease: string,
  options: DatasetImportOptions = {},
): Promise<UploadDatasetResponse> {
  const form = new FormData();
  form.append("nativePathLease", nativePathLease);
  appendImportOptions(form, options);

  return uploadTrainingDatasetForm(form);
}

async function uploadTrainingDatasetForm(
  form: FormData,
): Promise<UploadDatasetResponse> {
  const res = await authFetch("/api/hub/datasets/upload", {
    method: "POST",
    body: form,
  });

  if (!res.ok) {
    throw new Error(await readFastApiError(res, "Upload failed"));
  }

  return res.json();
}

type AiAssistMappingArgs = {
  columns: string[];
  samples: Record<string, unknown>[];
  datasetName?: string | null;
  hfToken?: string | null;
  modelName?: string | null;
  modelType?: "text" | "vision" | "audio" | "embeddings" | "decision" | null;
  signal?: AbortSignal;
};

export type AiAssistMappingResponse = {
  success: boolean;
  suggested_mapping?: Record<string, string> | null;
  warning?: string | null;
  system_prompt?: string | null;
  label_mapping?: Record<string, Record<string, string>> | null;
  dataset_type?: string | null;
  is_conversational?: boolean | null;
  user_notification?: string | null;
};

export async function aiAssistMapping({
  columns,
  samples,
  datasetName,
  hfToken,
  modelName,
  modelType,
  signal,
}: AiAssistMappingArgs): Promise<AiAssistMappingResponse> {
  const res = await authFetch("/api/hub/datasets/ai-assist-mapping", {
    method: "POST",
    signal,
    headers: {
      "Content-Type": "application/json",
      ...hubTokenHeader(hfToken),
    },
    body: JSON.stringify({
      columns,
      samples: samples.slice(0, 5),
      dataset_name: datasetName || undefined,
      model_name: modelName || undefined,
      model_type: modelType || undefined,
    }),
  });

  if (!res.ok) {
    throw new Error(await readFastApiError(res, "AI assist failed"));
  }

  return res.json();
}
