// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import type { GrpoPythonRewardIsolation } from "@/types/training";
import {
  type RewardPreviewItem,
  type RewardPreviewResponse,
  previewRewards,
} from "../api/rewards-api";

/** One preview request: with a row, the backend builds each reward's inputs as training does. */
export interface RewardPreviewRequest {
  rewards: RewardPreviewItem[];
  /** Replaces the row's answer cell; with no row, it stands in for every compare_to column. */
  reference: string | null;
  row?: Record<string, unknown> | null;
  mapping?: Record<string, string> | null;
  systemPrompt?: string | null;
  pythonRewardIsolation?: GrpoPythonRewardIsolation;
}

/** Debounced preview scoring; `revision` covers other inputs, e.g. a library rule edited in place. */
export function useRewardPreview(
  request: RewardPreviewRequest,
  completion: string,
  revision = "",
): { result: RewardPreviewResponse | null; error: string | null } {
  const key = JSON.stringify([request, completion, revision]);
  const [state, setState] = useState<{
    key: string;
    result: RewardPreviewResponse | null;
    error: string | null;
  }>({ key: "", result: null, error: null });
  const empty = request.rewards.length === 0;

  useEffect(() => {
    if (empty) {
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const result = await previewRewards(
          request.rewards,
          completion,
          request.reference,
          request.row ?? null,
          request.mapping ?? null,
          true,
          request.systemPrompt ?? null,
          request.pythonRewardIsolation ?? "required",
        );
        if (!cancelled) setState({ key, result, error: null });
      } catch (err) {
        if (!cancelled) {
          setState({
            key,
            result: null,
            error: err instanceof Error ? err.message : String(err),
          });
        }
      }
    }, 350);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // key stands for request, completion and revision, which are rebuilt every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  // A result for earlier inputs is not shown as the score of the current ones.
  return empty || state.key !== key
    ? { result: null, error: null }
    : { result: state.result, error: state.error };
}
