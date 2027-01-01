// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface KnowledgeBase {
  id: string;
  name: string;
  description?: string | null;
  createdAt?: string | null;
  documentCount?: number;
  /** Older servers omit both counts. */
  indexedCount?: number;
  indexingCount?: number;
  failedCount?: number;
}

export type DocumentStatus = "pending" | "running" | "completed" | "failed";

export interface RagDocument {
  id: string;
  filename: string;
  status: DocumentStatus;
  error?: string | null;
  unreadPages?: number[];
  numChunks?: number | null;
  kbId?: string | null;
  threadId?: string | null;
  projectId?: string | null;
  linkedFolderId?: string | null;
  managed: boolean;
  createdAt?: string | null;
}

export interface ListedDocument extends RagDocument {
  /** Only while the file is read; older servers omit it. */
  job?: { stage: string | null; progress: number };
}

export function isLinkedFolderManaged(document: RagDocument): boolean {
  return Boolean(document.managed || document.linkedFolderId);
}

export interface UploadedDocument extends RagDocument {
  sizeBytes?: number | null;
  sha256?: string | null;
  kbName?: string | null;
  projectName?: string | null;
}

export interface DocumentUploadResult {
  documentId: string;
  jobId: string;
  filename: string;
}

export interface TriedPassage {
  chunkId: string;
  documentId: string;
  filename: string;
  page: number | null;
  text: string;
  meaning: number | null;
  keywords: boolean;
  used: boolean;
}

export interface TriedSearch {
  results: TriedPassage[];
  bestMatch: number | null;
  clearsCutoff: boolean;
}

export type JobStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export type TerminalJobStatus = Extract<
  JobStatus,
  "completed" | "failed" | "cancelled"
>;

export function terminalJobStatus(status: JobStatus): TerminalJobStatus | null {
  return status === "completed" || status === "failed" || status === "cancelled"
    ? status
    : null;
}

export interface IndexJob {
  id: string;
  documentId: string;
  status: JobStatus;
  stage?: string | null;
  progress?: number | null;
  error?: string | null;
  numChunks?: number | null;
  unreadPages?: number[];
}

export interface JobEvent {
  type: "progress" | "complete" | "error";
  stage?: string | null;
  progress?: number | null;
  error?: string | null;
  num_chunks?: number | null;
  unread_pages?: number[];
}

export type LinkedFolderScopeType = "knowledge_base" | "project";

export interface LinkedFolderScope {
  type: LinkedFolderScopeType;
  id: string;
}

export type LinkedFolderStatus = "idle" | "syncing" | "error";

export interface LinkedFolder {
  id: string;
  displayName: string;
  scopeType: LinkedFolderScopeType;
  scopeId: string;
  scopeName?: string | null;
  status: LinkedFolderStatus;
  documentCount?: number;
  lastSyncedAt?: string | null;
  lastChangedAt?: string | null;
  error?: string | null;
  activeJobId?: string | null;
  createdAt?: string | null;
  skipped?: Partial<Record<LinkedFolderSkipReason, number>>;
  failures?: { path: string; error: string }[];
  failureCount?: number;
}

export type LinkedFolderSkipReason =
  | "gitignored"
  | "build_dirs"
  | "too_large"
  | "over_limit";

export function linkedFolderSourcesChanged(
  previous: LinkedFolder[] | null,
  current: LinkedFolder[],
): boolean {
  if (!previous) return false;
  const previousById = new Map(previous.map((folder) => [folder.id, folder]));
  if (
    previous.length !== current.length ||
    previous.some((folder) => !current.some((row) => row.id === folder.id))
  ) {
    return true;
  }
  return current.some((folder) => {
    const prior = previousById.get(folder.id);
    return (
      prior !== undefined &&
      (prior.documentCount !== folder.documentCount ||
        // lastSyncedAt moves every pass; older backends lack lastChangedAt.
        (prior.lastChangedAt ?? prior.lastSyncedAt) !==
          (folder.lastChangedAt ?? folder.lastSyncedAt))
    );
  });
}

export type FolderSyncMode = "sync" | "rebuild";

export interface FolderSyncJob {
  id: string;
  linkedFolderId: string;
  mode: FolderSyncMode;
  background?: boolean;
  status: JobStatus;
  stage?: string | null;
  progress?: number | null;
  discoveredFiles?: number;
  processedFiles?: number;
  indexedFiles?: number;
  removedFiles?: number;
  renamedFiles?: number;
  failedFiles?: number;
  /** Already indexed plus this pass's checked files. */
  syncedFiles?: number;
  error?: string | null;
}

export interface ReembedJob {
  id: string;
  status: Exclude<JobStatus, "pending">;
  done: number;
  failed: number;
  remaining: number;
  clippedChunks: number;
  progress: number;
  error: string | null;
}

export interface ReembedStatus {
  staleDocuments: number;
  staleArchived: number;
  job: ReembedJob | null;
}

/** Missing counts (older backends) count as a change. */
export function jobChangedSources(job: FolderSyncJob): boolean {
  if (
    job.indexedFiles === undefined &&
    job.removedFiles === undefined &&
    job.renamedFiles === undefined
  ) {
    return true;
  }
  return (
    (job.indexedFiles ?? 0) + (job.removedFiles ?? 0) + (job.renamedFiles ?? 0) >
    0
  );
}

export function folderJobHasWorkLeft(job: FolderSyncJob): boolean {
  if (job.discoveredFiles === undefined || job.syncedFiles === undefined) return true;
  return job.syncedFiles < job.discoveredFiles;
}

export interface FolderSyncJobEvent extends Partial<FolderSyncJob> {
  type: "progress" | "complete" | "error" | "cancelled";
}

export function retainActiveFolderJobs(
  folders: LinkedFolder[],
  jobs: Record<string, FolderSyncJob>,
): Record<string, FolderSyncJob> {
  const retained: Record<string, FolderSyncJob> = {};
  for (const folder of folders) {
    const job = jobs[folder.id];
    if (job && folder.activeJobId === job.id) retained[folder.id] = job;
  }
  return retained;
}

export const RAG_UPLOAD_ACCEPT = ".pdf,.txt,.md,.markdown,.docx,.html,.htm";

/** Mirrors backend `DOCUMENT_UPLOAD_EXTS`. */
export const RAG_DOCUMENT_UPLOAD_ACCEPT =
  ".doc,.docm,.dotx,.dotm,.xls,.xlt,.xlsx,.xlsm,.xltx,.xltm,.ppt,.pps,.pptx,.pptm,.potx,.potm,.ppsx,.ppsm,.odt,.ods,.odp,.ott,.ots,.otp,.msg,.eml,.mht,.mhtml,.rtf,.epub,.xhtml,.xht";
