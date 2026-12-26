// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { apiUrl } from "@/lib/api-base";
import {
  formatApiErrorBody,
  readFastApiError,
} from "@/lib/format-fastapi-error";
import { openStreamResponse } from "@/lib/open-stream-response";
import { takeSseFrame } from "@/lib/sse-framing";
import { commandGate, postCommandApproval } from "./command-approval";
import { DATA_DESIGNER_API_BASE, packagesGate } from "./packages";

export type JobCreateResponse = {
  // biome-ignore lint/style/useNamingConvention: api schema
  job_id: string;
};

export type PublishRecipeJobRequest = {
  repo_id: string;
  description: string;
  hf_token?: string | null;
  private?: boolean;
  artifact_path?: string | null;
};

export type PublishRecipeJobResponse = {
  success: boolean;
  url: string;
  message: string;
};

export type SourceProgressResponse = {
  source?: string | null;
  status?: string | null;
  repo?: string | null;
  resource?: string | null;
  page?: number | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  page_items?: number | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  fetched_items?: number | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  estimated_total?: number | null;
  percent?: number | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  rate_remaining?: number | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  retry_after_sec?: number | null;
  message?: string | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  updated_at?: number | null;
};

export type JobStatusResponse = {
  // biome-ignore lint/style/useNamingConvention: api schema
  job_id: string;
  status: string;
  stage?: string | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  current_column?: string | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  completed_columns?: string[] | null;
  batch?: {
    idx?: number | null;
    total?: number | null;
  };
  progress?: {
    done?: number | null;
    total?: number | null;
    percent?: number | null;
    // biome-ignore lint/style/useNamingConvention: api schema
    eta_sec?: number | null;
    rate?: number | null;
    ok?: number | null;
    failed?: number | null;
  };
  // biome-ignore lint/style/useNamingConvention: api schema
  column_progress?: {
    done?: number | null;
    total?: number | null;
    percent?: number | null;
    // biome-ignore lint/style/useNamingConvention: api schema
    eta_sec?: number | null;
    rate?: number | null;
    ok?: number | null;
    failed?: number | null;
  };
  // biome-ignore lint/style/useNamingConvention: api schema
  source_progress?: SourceProgressResponse | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  model_usage?: Record<string, unknown>;
  rows?: number | null;
  cols?: number | null;
  error?: string | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  has_analysis?: boolean;
  // biome-ignore lint/style/useNamingConvention: api schema
  dataset_rows?: number | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  artifact_path?: string | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  started_at?: number | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  finished_at?: number | null;
};

export type JobDatasetResponse = {
  dataset?: unknown[];
  total?: number;
  limit?: number;
  offset?: number;
};

export type JobEvent = {
  event: string;
  id: number | null;
  payload: Record<string, unknown>;
};

export type SeedInspectRequest = {
  // biome-ignore lint/style/useNamingConvention: api schema
  dataset_name: string;
  // biome-ignore lint/style/useNamingConvention: api schema
  hf_token?: string;
  subset?: string;
  split?: string;
  // biome-ignore lint/style/useNamingConvention: api schema
  preview_size?: number;
};

export type SeedInspectUploadRequest = {
  filename?: string;
  // biome-ignore lint/style/useNamingConvention: api schema
  content_base64?: string;
  // biome-ignore lint/style/useNamingConvention: api schema
  block_id?: string;
  // biome-ignore lint/style/useNamingConvention: api schema
  file_ids?: string[];
  // biome-ignore lint/style/useNamingConvention: api schema
  file_names?: string[];
  // biome-ignore lint/style/useNamingConvention: api schema
  preview_size?: number;
  // biome-ignore lint/style/useNamingConvention: api schema
  seed_source_type?: string;
  // biome-ignore lint/style/useNamingConvention: api schema
  unstructured_chunk_size?: number;
  // biome-ignore lint/style/useNamingConvention: api schema
  unstructured_chunk_overlap?: number;
};

export type SeedInspectResponse = {
  // biome-ignore lint/style/useNamingConvention: api schema
  dataset_name: string;
  // biome-ignore lint/style/useNamingConvention: api schema
  resolved_path: string;
  columns: string[];
  // biome-ignore lint/style/useNamingConvention: api schema
  preview_rows: Record<string, unknown>[];
  split?: string | null;
  subset?: string | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  resolved_paths?: string[] | null;
  // biome-ignore lint/style/useNamingConvention: api schema
  total_rows?: number | null;
};

export type ValidateError = {
  message: string;
  path?: string | null;
  code?: string | null;
};

export type ValidateResponse = {
  valid: boolean;
  errors: ValidateError[];
  // biome-ignore lint/style/useNamingConvention: api schema
  raw_detail?: string | null;
};

export type McpToolsListRequest = {
  // biome-ignore lint/style/useNamingConvention: api schema
  mcp_providers: Record<string, unknown>[];
  // biome-ignore lint/style/useNamingConvention: api schema
  timeout_sec?: number;
};

export type McpToolsProviderResult = {
  name: string;
  tools: string[];
  error?: string | null;
};

export type McpToolsListResponse = {
  providers: McpToolsProviderResult[];
  // biome-ignore lint/style/useNamingConvention: api schema
  duplicate_tools: Record<string, string[]>;
};

async function parseErrorResponse(response: Response): Promise<string> {
  const text = (await response.text()).trim();
  if (!text) {
    return "Request failed.";
  }
  try {
    const parsed = JSON.parse(text) as {
      // biome-ignore lint/style/useNamingConvention: api schema
      raw_detail?: string;
    };
    const formatted = formatApiErrorBody(parsed);
    if (formatted) return formatted;
    if (typeof parsed.raw_detail === "string" && parsed.raw_detail)
      return parsed.raw_detail;
    return text;
  } catch {
    return text;
  }
}

async function postJson<T>(path: string, payload: unknown): Promise<T> {
  const response = await commandGate.send(() =>
    packagesGate.send(() =>
      authFetch(`${DATA_DESIGNER_API_BASE}${path}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      }),
    ),
  );

  if (!response.ok) {
    throw new Error(await parseErrorResponse(response));
  }

  return response.json();
}

async function getJson<T>(path: string): Promise<T> {
  const response = await authFetch(`${DATA_DESIGNER_API_BASE}${path}`);
  if (!response.ok) {
    throw new Error(await parseErrorResponse(response));
  }
  return response.json();
}

function parseJobEvent(rawEvent: string): JobEvent | null {
  const lines = rawEvent.split(/\r?\n/);
  let eventName = "message";
  let id: number | null = null;
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim() || "message";
      continue;
    }
    if (line.startsWith("id:")) {
      const value = Number(line.slice(3).trim());
      id = Number.isFinite(value) ? value : null;
      continue;
    }
    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  if (dataLines.length === 0) {
    return null;
  }
  let payload: Record<string, unknown>;
  try {
    payload = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
  } catch {
    return null;
  }
  return {
    event: eventName,
    id,
    payload,
  };
}

export async function validateRecipe(
  payload: unknown,
): Promise<ValidateResponse> {
  return postJson<ValidateResponse>("/validate", payload);
}

export async function createRecipeJob(
  payload: unknown,
): Promise<JobCreateResponse> {
  return postJson<JobCreateResponse>("/jobs", payload);
}

export async function getRecipeJobStatus(
  jobId: string,
): Promise<JobStatusResponse> {
  return getJson<JobStatusResponse>(`/jobs/${encodeURIComponent(jobId)}/status`);
}

/** The server runs one recipe job at a time, whichever recipe or account started it. */
export async function isRecipeJobRunning(): Promise<boolean> {
  const response = await authFetch(`${DATA_DESIGNER_API_BASE}/jobs/current`);
  if (!response.ok) {
    return false;
  }
  const { status } = (await response.json()) as { status: string };
  return ["pending", "active", "cancelling", "busy"].includes(status);
}

export async function getRecipeJobAnalysis(
  jobId: string,
): Promise<Record<string, unknown>> {
  return getJson<Record<string, unknown>>(`/jobs/${encodeURIComponent(jobId)}/analysis`);
}

export async function getRecipeJobDataset(
  jobId: string,
  options?: {
    limit?: number;
    offset?: number;
  },
): Promise<JobDatasetResponse> {
  const limit = options?.limit ?? 20;
  const offset = options?.offset ?? 0;
  return getJson<JobDatasetResponse>(
    `/jobs/${encodeURIComponent(jobId)}/dataset?limit=${limit}&offset=${offset}`,
  );
}

export type RecipeJobDownloadFormat = "jsonl" | "parquet";

export async function downloadRecipeJobDataset(
  jobId: string,
  options?: {
    format?: RecipeJobDownloadFormat;
    artifactPath?: string | null;
    filename?: string | null;
  },
): Promise<{ url: string; filename: string }> {
  const params = new URLSearchParams();
  params.set("format", options?.format ?? "jsonl");
  if (options?.artifactPath) {
    params.set("artifact_path", options.artifactPath);
  }
  if (options?.filename) {
    params.set("filename", options.filename);
  }
  const { path, filename } = await getJson<{ path: string; filename: string }>(
    `/jobs/${encodeURIComponent(jobId)}/download-url?${params.toString()}`,
  );
  const base = DATA_DESIGNER_API_BASE.replace(/\/+$/, "");
  return { url: apiUrl(`${base}${path}`), filename };
}

export async function cancelRecipeJob(
  jobId: string,
): Promise<JobStatusResponse> {
  return postJson<JobStatusResponse>(`/jobs/${encodeURIComponent(jobId)}/cancel`, {});
}

export async function publishRecipeJob(
  jobId: string,
  payload: PublishRecipeJobRequest,
): Promise<PublishRecipeJobResponse> {
  return postJson<PublishRecipeJobResponse>(`/jobs/${encodeURIComponent(jobId)}/publish`, payload);
}

export async function inspectSeedDataset(
  payload: SeedInspectRequest,
): Promise<SeedInspectResponse> {
  return postJson<SeedInspectResponse>("/seed/inspect", payload);
}

export async function inspectSeedUpload(
  payload: SeedInspectUploadRequest,
): Promise<SeedInspectResponse> {
  return postJson<SeedInspectResponse>("/seed/inspect-upload", payload);
}

// biome-ignore lint/style/useNamingConvention: api schema
export type GithubEnvTokenStatus = { has_token: boolean };

export async function getGithubEnvTokenStatus(): Promise<GithubEnvTokenStatus> {
  return getJson<GithubEnvTokenStatus>("/seed/github/env-token");
}

export async function listMcpTools(
  payload: McpToolsListRequest,
): Promise<McpToolsListResponse> {
  return postJson<McpToolsListResponse>("/mcp/tools", payload);
}

/** False when the user declines an imported recipe's local command. */
export async function confirmImportedCommands(
  // biome-ignore lint/style/useNamingConvention: api schema
  mcp_providers: Record<string, unknown>[],
): Promise<boolean> {
  if (!mcp_providers.some((provider) => provider.imported === true)) {
    return true;
  }
  const response = await commandGate.confirm(() =>
    postCommandApproval({ mcp_providers }),
  );
  if (response === null) {
    return false;
  }
  if (!response.ok) {
    throw new Error(await parseErrorResponse(response));
  }
  return true;
}

export async function streamRecipeJobEvents(options: {
  jobId: string;
  signal: AbortSignal;
  lastEventId?: number | null;
  onOpen?: () => void;
  onEvent: (event: JobEvent) => void;
}): Promise<void> {
  const headers = new Headers();
  let query = "";
  if (typeof options.lastEventId === "number") {
    headers.set("Last-Event-ID", String(options.lastEventId));
    query = `?after=${options.lastEventId}`;
  }

  const response = await openStreamResponse(
    authFetch,
    `${DATA_DESIGNER_API_BASE}/jobs/${encodeURIComponent(options.jobId)}/events${query}`,
    { headers, signal: options.signal },
  );
  if (!response.ok) {
    throw new Error(await parseErrorResponse(response));
  }
  if (!response.body) {
    throw new Error("Job stream unavailable.");
  }

  options.onOpen?.();

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      for (
        let frame = takeSseFrame(buffer);
        frame;
        frame = takeSseFrame(buffer)
      ) {
        const rawEvent = frame.event;
        buffer = frame.remainder;

        if (rawEvent.startsWith("retry:")) {
          continue;
        }

        const parsed = parseJobEvent(rawEvent);
        if (parsed) {
          options.onEvent(parsed);
        }
      }
    }
  } finally {
    try {
      await reader.cancel();
    } catch {
      // already closed
    }
  }
}

type UnstructuredFileUploadResponse = {
  // biome-ignore lint/style/useNamingConvention: api schema
  file_id: string;
  filename: string;
  // biome-ignore lint/style/useNamingConvention: api schema
  size_bytes: number;
  status: "ok" | "error";
  error?: string;
};

export interface NativeUnstructuredUpload {
  nativePathLease: string;
  name: string;
  size: number;
}

export type UnstructuredUploadSource = File | NativeUnstructuredUpload;

export async function uploadUnstructuredFile(
  file: UnstructuredUploadSource,
  blockId: string,
  signal?: AbortSignal,
): Promise<UnstructuredFileUploadResponse> {
  const formData = new FormData();
  if (file instanceof File) formData.append("file", file);
  else formData.append("nativePathLease", file.nativePathLease);
  formData.append("block_id", blockId);

  const res = await authFetch(
    `${DATA_DESIGNER_API_BASE}/seed/upload-unstructured-file`,
    {
      method: "POST",
      body: formData,
      signal,
    },
  );

  if (res.status === 413) {
    return {
      file_id: "",
      filename: file.name,
      size_bytes: file.size,
      status: "error",
      error: await readFastApiError(res, "File too large"),
    };
  }

  if (!res.ok) {
    throw new Error(await readFastApiError(res, "Upload failed"));
  }

  return res.json();
}

export async function removeUnstructuredFile(
  blockId: string,
  fileId: string,
): Promise<void> {
  const res = await authFetch(
    `${DATA_DESIGNER_API_BASE}/seed/unstructured-file/${encodeURIComponent(blockId)}/${encodeURIComponent(fileId)}`,
    { method: "DELETE" },
  );
  if (!res.ok && res.status !== 404) {
    throw new Error("Failed to remove file");
  }
}

export async function removeUnstructuredBlock(blockId: string): Promise<void> {
  const res = await authFetch(
    `${DATA_DESIGNER_API_BASE}/seed/unstructured-block/${encodeURIComponent(blockId)}`,
    { method: "DELETE" },
  );
  if (!res.ok && res.status !== 404) {
    throw new Error("Failed to remove uploaded files");
  }
}
