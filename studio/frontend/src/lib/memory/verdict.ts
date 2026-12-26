// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MEMORY_FIT_TIGHT_RATIO } from "./thresholds.ts";

export type MemoryFitVerdict = "fits" | "tight" | "exceeds" | "unknown";

export type MemoryFitCause = "context" | "irreducible" | null;

export interface MemoryVerdict {
  verdict: MemoryFitVerdict;
  cause: MemoryFitCause;
}

export function classifyMemoryFit(
  bytes: number,
  capacityGb: number,
): MemoryFitVerdict {
  if (!Number.isFinite(bytes) || !Number.isFinite(capacityGb)) {
    return "unknown";
  }
  if (capacityGb <= 0 || bytes <= 0) {
    return "unknown";
  }
  const ratio = bytes / (capacityGb * 1024 ** 3);
  if (ratio > 1) {
    return "exceeds";
  }
  if (ratio > MEMORY_FIT_TIGHT_RATIO) {
    return "tight";
  }
  return "fits";
}

export function worseMemoryFit(
  a: MemoryFitVerdict,
  b: MemoryFitVerdict,
): MemoryFitVerdict {
  const rank: Record<MemoryFitVerdict, number> = {
    unknown: 0,
    fits: 1,
    tight: 2,
    exceeds: 3,
  };
  return rank[a] >= rank[b] ? a : b;
}

export type ModelMemoryStatus =
  | "unknown"
  | "fits"
  | "context-exceeds"
  | "model-exceeds";

/** tight maps to fits; the pressure colour shows it. */
export function toModelMemoryStatus(v: MemoryVerdict): ModelMemoryStatus {
  if (v.verdict === "unknown") return "unknown";
  if (v.verdict !== "exceeds") return "fits";
  return v.cause === "context" ? "context-exceeds" : "model-exceeds";
}

/** Lossy: loses `tight`. */
export function fromModelMemoryStatus(status: ModelMemoryStatus): MemoryVerdict {
  switch (status) {
    case "unknown":
      return { verdict: "unknown", cause: null };
    case "fits":
      return { verdict: "fits", cause: null };
    case "context-exceeds":
      return { verdict: "exceeds", cause: "context" };
    case "model-exceeds":
      return { verdict: "exceeds", cause: "irreducible" };
  }
}
