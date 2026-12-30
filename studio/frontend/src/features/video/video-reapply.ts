// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { h3ModeOf } from "../../lib/loaded-checkpoint.ts";
import type { VideoStatus } from "./api";

/** What Reapply loads: the model the page shows, whichever window or device loaded it. */
export function videoReapplyTarget(
  status: Pick<
    VideoStatus,
    "loaded" | "repo_id" | "display_repo_id" | "base_repo" | "model_kind" | "gguf_filename" | "h3_task" | "engine"
  > | null,
) {
  if (!status?.loaded || !status.repo_id) return null;
  const { repo_id: repoId, model_kind: kind, gguf_filename: filename, h3_task: task, base_repo: base } = status;
  const displayRepoId = status.display_repo_id ?? undefined;
  if (kind === "pipeline") {
    return { repoId, kind, displayRepoId, h3Task: h3ModeOf({ h3_task: task }) ?? undefined } as const;
  }
  if ((kind !== "gguf" && kind !== "single_file") || !filename) return null;
  // A base that differs from the default is only set through the API. The native engine takes none, and a repository
  // that is its own base is found by itself.
  const baseRepo = status.engine !== "sd_cpp" && base && base !== repoId ? base : undefined;
  return { repoId, kind, filename, displayRepoId, baseRepo } as const;
}
