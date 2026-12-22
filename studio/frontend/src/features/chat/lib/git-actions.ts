// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "../../../i18n/en/surfaces.ts";
import type { TranslationKey, useT } from "@/i18n";
import type { GitState } from "../api/project-git-api";

type Translate = ReturnType<typeof useT>;

export type SyncStep = "push" | "publish" | "pull" | "diverged";

/** What the branch and its remote need next. */
export function syncStep(state: GitState): SyncStep | null {
  const { branch, head, remote, operation, published, ahead, behind } = state;
  if (!branch || !head || !remote || operation) return null;
  const follows = state.upstream === `${remote}/${branch}`;
  if (follows && ahead && behind) return "diverged";
  if (behind && (follows || !ahead)) return "pull";
  if (!published) return "publish";
  return ahead ? "push" : null;
}

/** Why a commit has to wait, as the text to show. */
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
  filter: "chatExtras.git.errors.config",
  identity: "chatExtras.git.errors.identity",
  lfs: "chatExtras.git.errors.lfs",
  lfs_push: "chatExtras.git.errors.lfsPush",
  network: "chatExtras.git.errors.network",
  no_remote: "chatExtras.git.errors.noRemote",
  nothing: "chatExtras.edits.noChanges",
  overwrite: "chatExtras.git.errors.overwrite",
  rejected: "chatExtras.git.errors.rejected",
  shared: "chatExtras.git.errors.shared",
  tools_busy: "chatExtras.git.errors.toolsBusy",
  too_large: "chatExtras.git.errors.tooLarge",
  worktree_dirty: "chatExtras.git.errors.worktreeDirty",
};

/** A line to show, and what Git itself said when the line alone does not explain it. */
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
    description: files || undefined,
  };
}

/** The commit message in a model's reply: no fences, quotes or label around it. */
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
