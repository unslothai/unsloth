// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "../../../i18n/en/surfaces.ts";
import type { TranslationKey, useT } from "@/i18n";
import type { ProjectChangeScope, ProjectChanges } from "../api/chat-api";
import type {
  GitState,
  GithubAccount,
  PullRequest,
} from "../api/project-git-api";

type Translate = ReturnType<typeof useT>;

export type SyncStep =
  | "push"
  | "publish"
  | "pull"
  | "update"
  | "diverged"
  | "rewritten";

export function syncStep(state: GitState): SyncStep | null {
  const { branch, head, remote, operation, published, ahead, behind } = state;
  if (!branch || !head || !remote || operation) return null;
  const follows = state.upstream === `${remote}/${branch}`;
  if (state.incoming && (ahead || (state.upstream && !follows))) {
    if (state.rewritten) return "rewritten";
    return state.canUpdate || !ahead ? "update" : "diverged";
  }
  if (behind && (follows || !ahead)) return "pull";
  if (!published) return "publish";
  return ahead ? "push" : null;
}

export type FolderRead = {
  projectId: string;
  scope: ProjectChangeScope;
  /** Unset after a failed read, whose empty list must not count as fresh. */
  refresh?: string;
  data: ProjectChanges;
  failed?: boolean;
};

/** A repository stays one after a failed read, so another list can be picked. */
export function afterFailedRead(
  last: FolderRead | null,
  projectId: string,
  scope: ProjectChangeScope,
): FolderRead {
  const known = last?.projectId === projectId ? last : null;
  if (known?.scope === scope) return known;
  const { repo = false, branch = null, base } = known?.data ?? {};
  const data = { repo, branch, base, changes: [], truncated: false };
  return { projectId, scope, data, failed: true };
}

const GITHUB =
  /^(?:(?:www\.)?github\.com|ssh\.github\.com:443)\/([\w-]+)\/([\w.-]+)$/i;

export function githubRepository(state: GitState): string | null {
  const found = GITHUB.exec(state.remoteUrl ?? "");
  return found && `${found[1]}/${found[2]}`;
}

export function pullRequestUrl(state: GitState): string | null {
  const { published, mainBranch, operation, ahead, incoming } = state;
  if (!published || mainBranch || operation || ahead || incoming) return null;
  return newPullUrl(state);
}

export function canCreatePull(
  state: GitState,
  pulls: readonly PullRequest[] | null,
): boolean {
  if (!state.branch || !state.head || !githubRepository(state)) return false;
  if (state.operation || state.conflicts) return false;
  if (!state.mainBranch && state.incoming) return false;
  if (pulls?.some(({ state: at }) => at === "open" || at === "draft"))
    return false;
  if (state.changed > state.leftOut || state.ahead) return true;
  return state.published && !state.mainBranch && !pulls?.length;
}

export function branchNameFor(title: string): string {
  const words = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .slice(0, 50);
  return words.replace(/^-+|-+$/g, "") || "changes";
}

// Windows opens no address past 2081 characters.
const PULL_URL_MAX = 2000;

export function newPullUrl(
  state: GitState,
  written?: { title: string; body: string },
): string | null {
  const { branch } = state;
  const repository = githubRepository(state);
  if (!branch || !repository) return null;
  const name = branch.split("/").map(encodeURIComponent).join("/");
  const site = `https://github.com/${repository}`;
  const { title = "", body = "" } = written ?? {};
  // An empty body would keep the repository's template out.
  const texts: Record<string, string>[] = [{ title, body }, { title }];
  for (const text of texts) {
    if (!Object.values(text).every((value) => value.trim())) continue;
    const query = new URLSearchParams({ expand: "1", ...text });
    const filled = `${site}/compare/${name}?${query}`;
    if (filled.length <= PULL_URL_MAX) return filled;
  }
  return `${site}/pull/new/${name}`;
}

export type Unticked = {
  branch: string | null;
  head: string | null;
  paths: readonly string[];
};

export function untickedPlace(
  projectId: string | null,
  folder: string | null | undefined,
): string {
  return JSON.stringify([projectId, folder]);
}

const isListed = (files: readonly { path: string }[], path: string) =>
  files.some((file) => file.path === path);

export function stillUnticked(
  last: Unticked,
  { branch, head }: GitState,
  files: readonly { path: string }[],
): Unticked {
  const committed = branch === last.branch && head !== last.head;
  return {
    branch,
    head,
    paths: last.paths.filter((path) => !committed || isListed(files, path)),
  };
}

export type SignInStep = "code" | "install" | "signIn" | "refused";

export function signInStep(
  account: GithubAccount | null,
  refused: boolean,
): SignInStep | null {
  if (!account?.github) return null;
  if (account.code) return "code";
  if (account.signedIn && !refused) return null;
  if (!account.tool) return "install";
  return account.signedIn ? "refused" : "signIn";
}

export const signInDone = ({ completed, signedIn, error }: GithubAccount): boolean =>
  Boolean(completed && signedIn && !error);

export function signInErrorText(said: string, t: Translate): string {
  if (said === "access_denied")
    return t("chatExtras.git.signInCancelled");
  if (said === "expired_token")
    return t("chatExtras.git.signInExpired");
  return t("chatExtras.git.signInFailed");
}

export function commitChoice<File extends { path: string; oldPath?: string }>(
  state: GitState,
  files: readonly File[],
  ticked: Readonly<Record<string, boolean | undefined>>,
  truncated: boolean,
): {
  chosen: File[];
  count: number;
  paths: string[] | null;
  privateCount: number;
} {
  const leftOut = new Set([...state.large, ...state.secret]);
  const isTicked = ({ path }: File) => ticked[path] ?? !leftOut.has(path);
  const chosen = files.filter(isTicked);
  const everything =
    truncated &&
    files.every((file) => isTicked(file) !== leftOut.has(file.path)) &&
    Object.keys(ticked).every(
      (path) =>
        ticked[path] !== false || leftOut.has(path) || isListed(files, path),
    );
  return {
    chosen,
    count: everything ? state.changed - state.leftOut : chosen.length,
    paths: everything
      ? null
      : chosen.flatMap(({ path, oldPath }) =>
          oldPath ? [path, oldPath] : [path],
        ),
    privateCount:
      state.hidden + state.secret.filter((path) => !ticked[path]).length,
  };
}

export function commitBlock(
  state: GitState,
  running: boolean,
  t: Translate,
): string | null {
  if (state.operation)
    return t("chatExtras.git.unfinished", { operation: state.operation });
  if (state.conflicts) return t("chatExtras.git.errors.conflicts");
  if (!state.branch) return t("chatExtras.git.errors.detached");
  return running ? t("chatExtras.git.waitForReply") : null;
}

const ERRORS: Record<string, TranslationKey> = {
  auth: "chatExtras.git.errors.auth",
  branch_name: "chatExtras.git.errors.branchName",
  busy: "chatExtras.git.errors.busy",
  changed: "chatExtras.git.errors.changed",
  config: "chatExtras.git.errors.config",
  conflicts: "chatExtras.git.errors.conflicts",
  detached: "chatExtras.git.errors.detached",
  diverged: "chatExtras.git.diverged",
  edits: "chatExtras.git.errors.edits",
  filter: "chatExtras.git.errors.config",
  identity: "chatExtras.git.errors.identity",
  lfs: "chatExtras.git.errors.lfs",
  lfs_push: "chatExtras.git.errors.lfsPush",
  loose: "chatExtras.git.errors.loose",
  merge_conflicts: "chatExtras.git.errors.mergeConflicts",
  network: "chatExtras.git.errors.network",
  no_remote: "chatExtras.git.errors.noRemote",
  nothing: "chatExtras.edits.noChanges",
  overwrite: "chatExtras.git.errors.overwrite",
  pull: "chatExtras.git.errors.pull",
  rejected: "chatExtras.git.errors.rejected",
  remote_rules: "chatExtras.git.errors.remoteRules",
  replying: "chatExtras.git.waitForReply",
  rewritten: "chatExtras.git.rewritten",
  shared: "chatExtras.git.errors.shared",
  sign_in: "chatExtras.git.errors.signIn",
  taken: "chatExtras.git.errors.taken",
  tools_busy: "chatExtras.git.errors.toolsBusy",
  too_large: "chatExtras.git.errors.tooLarge",
  unreadable: "chatExtras.git.errors.unreadable",
  worktree_dirty: "chatExtras.git.errors.worktreeDirty",
};

export function gitErrorText(
  error: unknown,
  t: Translate,
): { title: string; description?: string } {
  const {
    code,
    message,
    paths = [],
  } = error as {
    code?: string;
    message?: string;
    paths?: string[];
  };
  if (code === "operation")
    return {
      title: t("chatExtras.git.unfinished", { operation: message ?? "" }),
    };
  const key = code ? ERRORS[code] : undefined;
  if (!key)
    return {
      title: t("chatExtras.git.errors.failed"),
      description: message || undefined,
    };
  const files = paths.slice(0, 3).join(", ") + (paths.length > 3 ? "…" : "");
  return {
    title: t(key, { name: message ?? "" }),
    description: (code === "remote_rules" || code === "pull" ? message : files) || undefined,
  };
}

export function draftedMessage(reply: string): string {
  const lines = reply
    .trim()
    .split(/\r?\n/)
    .filter((line) => !line.trim().startsWith("```"));
  while (lines.length && !lines[0].trim()) lines.shift();
  if (!lines.length) return "";
  const title = lines[0]
    .trim()
    .replace(/^(?:[#*>\s]+|commit message:\s*)+/i, "")
    .replace(/^(["'`])(.*)\1$/, "$2")
    .replace(/^this commit will\s+(.)/i, (_, first: string) =>
      first.toUpperCase(),
    )
    .replace(/[*\s.]+$/, "");
  return [title, ...lines.slice(1)].join("\n").trim();
}
