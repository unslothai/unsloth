// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import type { ProjectRecord } from "../types";

export type GitState = {
  branch: string | null;
  head: string | null;
  remote: string | null;
  remoteUrl: string | null;
  published: boolean;
  upstream: string | null;
  ahead: number;
  behind: number;
  /** Commits the pushed copy of this branch has and this one lacks. */
  incoming: number;
  /** This Git can merge without touching the folder. */
  canUpdate: boolean;
  mainBranch: boolean;
  operation: string | null;
  conflicts: number;
  changed: number;
  hidden: number;
  large: string[];
  hooks: boolean;
  /** Git knows who is committing. */
  identity: boolean;
  worktree: boolean;
  last: { sha: string; subject: string; undoable: boolean } | null;
};

export type GitCommit = {
  sha: string;
  author: string;
  date: number;
  subject: string;
  /** No remote has it yet. */
  local: boolean;
};

export type GitBranch = {
  name: string;
  current: boolean;
  /** The other folder that has it checked out. */
  worktree?: string | null;
  remote?: string;
};

/** Git, or a check before it, said no. Nothing changed. */
export class GitError extends Error {
  readonly code: string;
  readonly paths: string[];
  constructor(code: string, message: string, paths: string[] = []) {
    super(message);
    this.code = code;
    this.paths = paths;
  }
}

async function request<T>(
  projectId: string,
  path: string,
  init?: { body?: object; method?: string; signal?: AbortSignal },
): Promise<T> {
  const response = await authFetch(
    `/api/chat/projects/${encodeURIComponent(projectId)}/git${path}`,
    {
      method: init?.method ?? (init?.body ? "POST" : "GET"),
      signal: init?.signal,
      ...(init?.body
        ? {
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(init.body),
          }
        : {}),
    },
  );
  const data = await response.json().catch(() => null);
  if (response.ok) return data as T;
  const detail = (data as { detail?: unknown } | null)?.detail;
  if (detail && typeof detail === "object" && "code" in detail) {
    const { code, message, paths } = detail as GitError;
    throw new GitError(code, message, paths);
  }
  throw new GitError("failed", typeof detail === "string" ? detail : "");
}

/** Null when this person cannot change the repository from here; `refused` says why, if there is a reason. */
export async function getGitState(
  projectId: string,
  signal?: AbortSignal,
): Promise<{ state: GitState | null; refused: GitError | null }> {
  const { writable, code, message, ...state } = await request<
    GitState & { writable: boolean; code?: string; message?: string }
  >(projectId, "", { signal });
  return {
    state: writable ? state : null,
    refused:
      code && code !== "unsupported" ? new GitError(code, message ?? "") : null,
  };
}

export const gitCommit = (
  projectId: string,
  body: { message: string; paths: string[] | null; head: string | null },
) =>
  request<{ sha: string; subject: string; files: number }>(
    projectId,
    "/commit",
    { body },
  );

export const gitSetIdentity = (
  projectId: string,
  body: { name: string; email: string },
) =>
  request<{ identity: boolean }>(projectId, "/identity", {
    body,
    method: "PUT",
  });

export const gitUndoCommit = (projectId: string, head: string) =>
  request<{ message: string }>(projectId, "/undo-commit", { body: { head } });

export const gitPush = (
  projectId: string,
  body: { branch: string; head: string; url: string },
) => request<{ remote: string }>(projectId, "/push", { body });

export const gitPull = (projectId: string, branch: string) =>
  request<{ commits: number }>(projectId, "/pull", { body: { branch } });

/** Merges the pushed copy of the branch in. A conflict changes nothing. */
export const gitUpdate = (projectId: string, branch: string, head: string) =>
  request<{ commits: number }>(projectId, "/update", {
    body: { branch, head },
  });

export const gitDiscard = (
  projectId: string,
  body: { paths: string[] | null; head: string | null },
) =>
  request<{ saved: string; failed: string[] }>(projectId, "/discard", { body });

export const gitRestore = (projectId: string, saved: string) =>
  request<{ files: number }>(projectId, "/restore", { body: { saved } });

export const gitBranches = (
  projectId: string,
  query: string,
  signal?: AbortSignal,
) =>
  request<{ branches: GitBranch[]; truncated: boolean }>(
    projectId,
    `/branches?${new URLSearchParams({ q: query })}`,
    { signal },
  );

export const gitSwitch = (
  projectId: string,
  body: { name: string; create?: boolean; remote?: string },
) => request<{ branch: string }>(projectId, "/switch", { body });

export const gitLog = (projectId: string, skip: number, signal?: AbortSignal) =>
  request<{ commits: GitCommit[]; more: boolean }>(
    projectId,
    `/log?skip=${skip}`,
    { signal },
  );

export const gitDraft = (
  projectId: string,
  paths: string[],
  signal: AbortSignal,
) =>
  request<{ text: string }>(projectId, "/draft", { body: { paths }, signal });

export const gitOpenWorktree = (projectId: string, branch: string) =>
  request<ProjectRecord>(projectId, "/worktrees", { body: { branch } });

export const gitRemoveWorktree = (projectId: string) =>
  request<ProjectRecord>(projectId, "/worktree", { method: "DELETE" });
