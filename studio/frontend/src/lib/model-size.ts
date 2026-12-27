// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const PARAM_COUNT_RE = /(?:^|[-_])(\d+(?:\.\d+)?)[Bb](?:[-_]|$)/;

function matchParamCount(id: string): RegExpMatchArray | null {
  const name = id.split("/").pop() ?? id;
  return name.match(PARAM_COUNT_RE);
}

export function extractParamLabel(id: string): string | null {
  const m = matchParamCount(id);
  return m ? `${m[1]}B` : null;
}

export function parseParamCountB(id: string): number | null {
  const m = matchParamCount(id);
  if (!m) return null;
  const v = Number.parseFloat(m[1]);
  return Number.isFinite(v) ? v : null;
}

/** gguf.total may count only a drafter. */
export function ggufRepoParams(
  id: string,
  ggufTotal: number | undefined,
): number | undefined {
  const fromName = (parseParamCountB(id) ?? 0) * 1e9;
  const total = ggufTotal ?? 0;
  const largest = Math.max(fromName, total);
  return largest > 0 ? largest : undefined;
}
