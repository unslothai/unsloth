// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { onRemote } from "../lib/sign-in-refused";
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
  incoming: number;
  canUpdate: boolean;
  rewritten: boolean;
  mainBranch: boolean;
  replying: string[];
  inUse: boolean;
  operation: string | null;
  conflicts: number;
  changed: number;
  hidden: number;
  large: string[];
  secret: string[];
  leftOut: number;
  hooks: boolean;
  identity: boolean;
  worktree: boolean;
  last: { sha: string; subject: string; undoable: boolean } | null;
  /** Per changed file: the same stamp as before means the same uncommitted diff. */
  stamps?: Record<string, string>;
};

export type GitRef = {
  kind: "head" | "branch" | "remote" | "tag";
  name: string;
};

export type GitCommit = {
  sha: string;
  parents: string[];
  author: string;
  avatar: string | null;
  date: number;
  subject: string;
  pull: number | null;
  refs: GitRef[];
  local: boolean;
};

export type GitLog = {
  commits: GitCommit[];
  more: boolean;
  total: number | null;
  compared: { base: string; ahead: number; behind: number } | null;
  github: string | null;
};

export type PullRequest = {
  number: number;
  title: string;
  url: string;
  state: "open" | "draft" | "merged" | "closed";
  added: number;
  removed: number;
  comments: number;
  checks: {
    state: "passed" | "pending" | "failed";
    passed: number;
    total: number;
  } | null;
};

export type GitBranch = {
  name: string;
  current: boolean;
  worktree?: string | null;
  remote?: string;
};

export type GithubAccount = {
  github: boolean;
  completed?: boolean;
  signedIn?: boolean;
  tool?: boolean;
  install?: string | null;
  code?: string | null;
  error?: string | null;
};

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

export const getPullRequests = (projectId: string, signal?: AbortSignal) =>
  request<{ pulls: PullRequest[] | null }>(projectId, "/pulls", { signal }).then(
    ({ pulls }) => pulls,
  );

export const getPullTarget = (projectId: string) =>
  onRemote(projectId, "read", () =>
    request<{ defaultBranch: string; repository: string | null }>(
      projectId,
      "/pulls/target",
    ),
  );

export const createPullRequest = (
  projectId: string,
  body: { title: string; body: string; draft: boolean; branch: string; head: string },
) => request<{ number: number; url: string }>(projectId, "/pulls", { body });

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
) => onRemote(projectId, "push", () => request<{ remote: string }>(projectId, "/push", { body }));

export const gitAccount = (projectId: string, signal?: AbortSignal, read = false) =>
  request<GithubAccount>(projectId, read ? "/account?read=true" : "/account", { signal });

export const gitSignIn = (projectId: string, read = false) =>
  request<GithubAccount>(projectId, read ? "/sign-in?read=true" : "/sign-in", { method: "POST" });

export const gitCancelSignIn = (projectId: string, read = false) =>
  request<GithubAccount>(projectId, read ? "/sign-in?read=true" : "/sign-in", { method: "DELETE" });

export const gitPull = (projectId: string, branch: string) =>
  onRemote(projectId, "read", () =>
    request<{ commits: number }>(projectId, "/pull", { body: { branch } }),
  );

export const gitUpdate = (projectId: string, branch: string, head: string) =>
  onRemote(projectId, "read", () =>
    request<{ commits: number }>(projectId, "/update", { body: { branch, head } }),
  );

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
  request<{
    branches: GitBranch[];
    truncated: boolean;
    replying: string[];
  }>(projectId, `/branches?${new URLSearchParams({ q: query })}`, { signal });

export const gitSwitch = (
  projectId: string,
  body: { name: string; create?: boolean; remote?: string },
) => request<{ branch: string }>(projectId, "/switch", { body });

export const gitLog = (
  projectId: string,
  ask: { skip: number; limit: number; query: string; every: boolean },
  signal?: AbortSignal,
) =>
  request<GitLog>(
    projectId,
    `/log?${new URLSearchParams({
      skip: String(ask.skip),
      limit: String(ask.limit),
      q: ask.query,
      every: String(ask.every),
    })}`,
    { signal },
  );

export const gitFetch = (projectId: string) =>
  onRemote(projectId, "read", () =>
    request<{ remotes: number }>(projectId, "/fetch", { method: "POST" }),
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
  request<ProjectRecord & { savedEdits: Record<string, string> }>(projectId, "/worktree", { method: "DELETE" });
