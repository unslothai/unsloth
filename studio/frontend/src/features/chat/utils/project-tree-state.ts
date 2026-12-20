// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Projects-page expand/collapse state, persisted across reloads. Ids only:
// a deleted project/folder id is pruned on read so stale entries neither
// accumulate nor resurrect rows that no longer exist.

export const PROJECT_TREE_STATE_KEY = "unsloth:projects-page-tree-state";

export type ProjectTreeState = {
  openProjectIds: string[];
  openFolderIds: string[];
};

type StorageLike = Pick<Storage, "getItem" | "setItem">;

function readIdList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const entry of value) {
    if (typeof entry !== "string" || !entry || seen.has(entry)) continue;
    seen.add(entry);
    out.push(entry);
  }
  return out;
}

export function parseProjectTreeState(raw: string | null): ProjectTreeState {
  if (!raw) return { openProjectIds: [], openFolderIds: [] };
  try {
    const parsed = JSON.parse(raw) as Partial<ProjectTreeState> | null;
    if (!parsed || typeof parsed !== "object") {
      return { openProjectIds: [], openFolderIds: [] };
    }
    return {
      openProjectIds: readIdList(parsed.openProjectIds),
      openFolderIds: readIdList(parsed.openFolderIds),
    };
  } catch {
    return { openProjectIds: [], openFolderIds: [] };
  }
}

export function pruneProjectTreeState(
  state: ProjectTreeState,
  validProjectIds: ReadonlySet<string>,
  validFolderIds: ReadonlySet<string>,
): ProjectTreeState {
  return {
    openProjectIds: state.openProjectIds.filter((id) =>
      validProjectIds.has(id),
    ),
    openFolderIds: state.openFolderIds.filter((id) => validFolderIds.has(id)),
  };
}

export function readProjectTreeState(
  storage: StorageLike | null | undefined,
): ProjectTreeState {
  try {
    return parseProjectTreeState(
      storage?.getItem(PROJECT_TREE_STATE_KEY) ?? null,
    );
  } catch {
    return { openProjectIds: [], openFolderIds: [] };
  }
}

export function writeProjectTreeState(
  storage: StorageLike | null | undefined,
  state: ProjectTreeState,
): void {
  try {
    storage?.setItem(PROJECT_TREE_STATE_KEY, JSON.stringify(state));
  } catch {
    // Private mode / quota: expansion state is a nicety, never worth throwing over.
  }
}

/** `window.localStorage` itself can throw (denied storage); resolve it safely. */
export function safeLocalStorage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function initialOpenIds(
  storage: StorageLike | null | undefined,
  kind: "openProjectIds" | "openFolderIds",
): ReadonlySet<string> {
  return new Set(readProjectTreeState(storage)[kind]);
}
