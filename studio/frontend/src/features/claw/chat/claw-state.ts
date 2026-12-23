// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatTaskDuration } from "@/features/chat";
import type { ClawStatus } from "../types";

export type ClawRunState = "running" | "starting" | "stopped" | "error";

export function clawRunState(status: ClawStatus | null, busy: "start" | "stop" | "reboot" | "delete" | null): ClawRunState {
  if (busy === "start" || status?.starting) return "starting";
  if (status?.running) return "running";
  if (status?.last_error) return "error";
  return "stopped";
}

export function elapsedLabel(since: number | null, now: number): string {
  return since ? formatTaskDuration((now - since) / 1000) : "";
}

export function modelLabel(model: string | null | undefined): string {
  if (!model) return "";
  const name = model.split("/").pop() ?? model;
  return name.replace(/:.*$/, "").replace(/-GGUF$/i, "");
}

/** The model that answers when it isn't the one the picker names. */
export function answeringInstead(status: ClawStatus | null): string {
  if (!(status?.running && status.model.loaded_instead)) return "";
  const { id, name, variant } = status.model;
  const label = modelLabel(name);
  // Only the quant tells two copies of the same model apart.
  return variant && label === modelLabel(id) ? `${label} ${variant}` : label;
}
