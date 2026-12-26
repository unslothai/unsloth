// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type PollSignal,
  disposableTimeoutSignal,
  pollSignal,
  withAbort,
} from "@/features/hub/lib/abort-signals";

export const GGUF_VARIANTS_TIMEOUT_MS = 30_000;

export interface GgufVariantsRequestOptions {
  localOnly?: boolean;
  preferLocalCache?: boolean;
  includeCacheLocations?: boolean;
  localPath?: string | null;
  signal?: AbortSignal;
}

export function ggufVariantsQuery(
  repoId: string,
  options: GgufVariantsRequestOptions | undefined,
  offline: boolean,
): URLSearchParams {
  const localOnly = options?.localOnly === true || offline;
  const params = new URLSearchParams({ repo_id: repoId });
  if (options?.includeCacheLocations !== false) {
    params.set("include_cache_locations", "true");
  }
  if (options?.preferLocalCache || localOnly) {
    params.set("prefer_local_cache", "true");
  }
  const localPath = options?.localPath?.trim();
  if (localPath) {
    params.set("local_path", localPath);
  }
  if (localOnly) {
    params.set("offline", "true");
  }
  return params;
}

/** Folds caller abort with the timeout; callers MUST dispose the result once settled. */
export function ggufVariantsAbort(signal?: AbortSignal): PollSignal {
  return signal
    ? pollSignal(signal, GGUF_VARIANTS_TIMEOUT_MS)
    : disposableTimeoutSignal(GGUF_VARIANTS_TIMEOUT_MS);
}

/** Settles on abort or timeout regardless: authFetch's shared 401 refresh ignores the signal. */
export function runBoundedVariantsRequest<T>(
  signal: AbortSignal | undefined,
  request: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const abort = ggufVariantsAbort(signal);
  let started: Promise<T>;
  try {
    started = request(abort.signal);
  } catch (err) {
    abort.dispose();
    return Promise.reject(err);
  }
  return withAbort(started, abort.signal).finally(() => abort.dispose());
}
