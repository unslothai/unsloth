// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type RemoteCodeSeverity = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";

export interface RemoteCodeSnippetRow {
  number: number;
  text: string;
  isMatch: boolean;
  matchStart?: number;
  matchEnd?: number;
}

export interface RemoteCodeFinding {
  severity: RemoteCodeSeverity;
  file: string;
  check: string;
  evidence?: string;
  line?: number | null;
  snippet?: RemoteCodeSnippetRow[];
}

export interface RemoteCodeSource {
  source: string;
  files: string[];
}

export interface UnsafeFile {
  path: string;
  level: string;
}

export type RemoteCodeBlockCause =
  | "unsafe_files"
  | "critical_findings"
  | "gguf_flagged"
  | "unscanned_weights"
  | "managed_refused"
  | "not_on_source"
  | "unscannable";

export interface RemoteCodeScan {
  blockCause: RemoteCodeBlockCause | null;
  blockSource: string;
  blockTarget: string | null;
  requiresTrustRemoteCode: boolean;
  approvable: boolean;
  maxSeverity: RemoteCodeSeverity | null;
  fingerprint: string | null;
  findings: RemoteCodeFinding[];
  findingsSummary: string;
  // False when the owner turned the custom code check off.
  scanned: boolean;
  codeSources: RemoteCodeSource[];
  modelName: string;
  createdByScan: boolean;
  scanCreatedRepos: string[];
  unsafeFiles: UnsafeFile[];
  securityBlocked: boolean;
  // This user already approved this commit and fingerprint.
  alreadyApproved: boolean;
  provider: string | null;
}
