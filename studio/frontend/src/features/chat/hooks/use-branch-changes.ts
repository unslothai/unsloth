// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { visibleInterval } from "@/lib/visible-interval";
import { useEffect, useState } from "react";
import { create } from "zustand";
import { getProjectChanges } from "../api/chat-api";
import {
  type GitState,
  type PullRequest,
  getPullRequests,
} from "../api/project-git-api";
import { githubRepository } from "../lib/git-actions";

const PULLS_POLL_MS = 60_000;

const usePullsStore = create<Record<string, PullRequest[] | null>>(() => ({}));

/** Undefined until GitHub answers, null when it cannot be asked. A failed read keeps the last answer. */
export function usePullRequests(
  projectId: string | null,
  state: GitState | null,
  refresh: string,
): PullRequest[] | null | undefined {
  const pushed =
    state?.published && !state.mainBranch && githubRepository(state);
  const key = projectId && pushed ? `${projectId}:${state.branch}` : null;
  const head = state?.head;
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh and head only ask again
  useEffect(() => {
    if (!projectId || !key) return;
    const controller = new AbortController();
    const read = async () => {
      const pulls = await getPullRequests(projectId, controller.signal).catch(() => null);
      if (!controller.signal.aborted)
        usePullsStore.setState((known) => ({ [key]: pulls ?? known[key] ?? null }));
    };
    void read();
    const stop = visibleInterval(() => void read(), PULLS_POLL_MS);
    return () => {
      stop();
      controller.abort();
    };
  }, [projectId, key, head, refresh]);
  return usePullsStore((known) => (key ? known[key] : null));
}

export function useUncommittedCounts(
  projectId: string | null,
  state: GitState | null,
  refresh: string,
): { added: number; removed: number } | null {
  const [read, setRead] = useState<{ of: string; added: number; removed: number } | null>(null);
  const changed = state?.changed ?? 0;
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh only asks again
  useEffect(() => {
    if (!projectId || !changed) return;
    const controller = new AbortController();
    getProjectChanges(projectId, controller.signal, "uncommitted").then(
      ({ changes, truncated }) =>
        setRead(
          truncated
            ? null
            : {
                of: projectId,
                added: changes.reduce((sum, { added = 0 }) => sum + added, 0),
                removed: changes.reduce((sum, { removed = 0 }) => sum + removed, 0),
              },
        ),
      () => undefined,
    );
    return () => controller.abort();
  }, [projectId, changed, refresh]);
  if (read?.of !== projectId || !(read.added || read.removed)) return null;
  return { added: read.added, removed: read.removed };
}
