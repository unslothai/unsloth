// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type {
  RemoteCodeBlockCause,
  RemoteCodeFinding,
  RemoteCodeScan,
  RemoteCodeSeverity,
  RemoteCodeSnippetRow,
  UnsafeFile,
} from "../types";

interface SnippetRowResponse {
  number: number;
  text: string;
  is_match: boolean;
  match_start?: number;
  match_end?: number;
}

interface FindingResponse {
  severity: string;
  file: string;
  check: string;
  evidence?: string;
  line?: number | null;
  snippet?: SnippetRowResponse[];
}

export interface GgufReviewResponse {
  error_kind: "gguf_review_required" | "gguf_blocked";
  model_name: string;
  approvable: boolean;
  fingerprint: string;
  max_severity: string;
  findings: FindingResponse[];
  findings_summary?: string;
}

interface RemoteCodeScanResponse {
  block_cause?: string | null;
  block_source?: string;
  block_target?: string | null;
  requires_trust_remote_code?: boolean;
  has_remote_code?: boolean;
  approvable?: boolean;
  max_severity?: string | null;
  fingerprint?: string | null;
  findings?: FindingResponse[];
  findings_summary?: string;
  scanned?: boolean;
  code_sources?: Array<{ source: string; files: string[] }>;
  model_name?: string;
  created_by_scan?: boolean;
  scan_created_repos?: string[];
  unsafe_files?: Array<{ path?: string; level?: string }>;
  security_blocked?: boolean;
  already_approved?: boolean;
  provider?: string | null;
}

function parseFindings(findings: FindingResponse[] | undefined): RemoteCodeFinding[] {
  return (findings ?? []).map((f) => ({
    severity: f.severity as RemoteCodeSeverity,
    file: f.file,
    check: f.check,
    evidence: f.evidence,
    line: f.line ?? null,
    snippet: (f.snippet ?? []).map(
      (r): RemoteCodeSnippetRow => ({
        number: r.number,
        text: r.text,
        isMatch: r.is_match,
        matchStart: r.match_start,
        matchEnd: r.match_end,
      }),
    ),
  }));
}

export function ggufReviewScan(review: GgufReviewResponse): RemoteCodeScan {
  return {
    blockCause: "gguf_flagged",
    blockSource: "",
    blockTarget: null,
    requiresTrustRemoteCode: false,
    approvable: review.approvable,
    maxSeverity: review.max_severity as RemoteCodeSeverity,
    fingerprint: review.fingerprint,
    findings: parseFindings(review.findings),
    findingsSummary: review.findings_summary ?? "",
    scanned: true,
    codeSources: [],
    modelName: review.model_name,
    createdByScan: false,
    scanCreatedRepos: [],
    unsafeFiles: [],
    securityBlocked: false,
    alreadyApproved: false,
    provider: null,
  };
}

export async function approveGgufReview(fingerprint: string, request = authFetch): Promise<void> {
  const response = await request("/api/models/gguf-review/approve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fingerprint }),
  });
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
}

/** The token rides in the POST body, never the URL. */
export async function getRemoteCodeScan(
  modelName: string,
  hfToken?: string | null,
  options?: {
    preferLocalCache?: boolean;
    modelLocalPath?: string | null;
    modelSnapshotPath?: string | null;
    modelSnapshotRepoId?: string | null;
    request?: typeof authFetch;
  },
): Promise<RemoteCodeScan> {
  const response = await (options?.request ?? authFetch)("/api/models/remote-code-scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_name: modelName,
      hf_token: hfToken ?? null,
      prefer_local_cache: options?.preferLocalCache ?? false,
      model_local_path: options?.modelLocalPath ?? null,
      model_snapshot_path: options?.modelSnapshotPath ?? null,
      model_snapshot_repo_id: options?.modelSnapshotRepoId ?? null,
    }),
  });
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
  const data = (await response.json()) as RemoteCodeScanResponse;
  const findings = parseFindings(data.findings);
  const unsafeFiles: UnsafeFile[] = (data.unsafe_files ?? []).map((u) => ({
    path: u.path ?? "",
    level: u.level ?? "unsafe",
  }));
  return {
    blockCause: (data.block_cause as RemoteCodeBlockCause | null) ?? null,
    blockSource: data.block_source ?? "Hugging Face",
    blockTarget: data.block_target ?? null,
    requiresTrustRemoteCode: Boolean(
      data.requires_trust_remote_code ?? data.has_remote_code,
    ),
    approvable: data.approvable ?? true,
    maxSeverity: (data.max_severity as RemoteCodeSeverity | null) ?? null,
    fingerprint: data.fingerprint ?? null,
    findings,
    findingsSummary: data.findings_summary ?? "",
    scanned: data.scanned ?? true,
    codeSources: data.code_sources ?? [],
    modelName: data.model_name ?? modelName,
    createdByScan: Boolean(data.created_by_scan),
    // Older backends lack scan_created_repos.
    scanCreatedRepos:
      data.scan_created_repos ??
      (data.created_by_scan ? [data.model_name ?? modelName] : []),
    unsafeFiles,
    securityBlocked: Boolean(data.security_blocked),
    alreadyApproved: Boolean(data.already_approved),
    provider: data.provider ?? null,
  };
}

/** Purges only the metadata cache the scan created, never weights. */
export async function discardRemoteCodeDownload(
  modelName: string,
  request = authFetch,
): Promise<void> {
  try {
    await request("/api/models/discard-remote-code", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_name: modelName }),
    });
  } catch {
    // Best-effort cleanup; ignore failures.
  }
}
