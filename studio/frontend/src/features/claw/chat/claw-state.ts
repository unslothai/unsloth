// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatTaskDuration } from "@/features/chat";
import type { ClawStatus } from "../types";

export type ClawRunState = "running" | "starting" | "stopped" | "error";

/** The header's state pill. */
export function clawRunState(status: ClawStatus | null, busy: "start" | "stop" | null): ClawRunState {
  if (busy === "start" || status?.starting) return "starting";
  if (status?.running) return "running";
  if (status?.last_error) return "error";
  return "stopped";
}

/** "3 min", "45s": how long the current turn has run. */
export function elapsedLabel(since: number | null, now: number): string {
  return since ? formatTaskDuration((now - since) / 1000) : "";
}

/** A short model label: the repo's last part without the GGUF suffix. */
export function modelLabel(model: string | null | undefined): string {
  if (!model) return "";
  const name = model.split("/").pop() ?? model;
  // The variant first ("Model-GGUF:Q4_K_M"), then the GGUF suffix.
  return name.replace(/:.*$/, "").replace(/-GGUF$/i, "");
}
