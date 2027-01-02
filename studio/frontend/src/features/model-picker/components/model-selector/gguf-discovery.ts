// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GgufVariantDetail, GgufVariantsResponse } from "@/features/chat";

function withHubState<V extends GgufVariantDetail>(
  local: V,
  published: V | undefined,
): V {
  const drafter = local.pending_drafter_filename ? local : published;
  return {
    ...published,
    ...local,
    update_available: published?.update_available ?? local.update_available,
    task_default: published?.task_default ?? local.task_default,
    pending_drafter_filename: drafter?.pending_drafter_filename,
    pending_drafter_size_bytes: drafter?.pending_drafter_size_bytes,
    ...(published
      ? {
          size_bytes: published.size_bytes,
          download_size_bytes: published.download_size_bytes,
        }
      : {}),
    // A newer revision's value wins, even 0.
    lookup_table_bytes: published?.update_available
      ? (published.lookup_table_bytes ?? 0)
      : published
        ? local.lookup_table_bytes || published.lookup_table_bytes
        : local.lookup_table_bytes,
  };
}

// Local and Hub listings can name one file with different quant keys (Q8_0 vs kokoro-82m/Q8_0).
// Matching by filename keeps one row per file instead of showing the same checkpoint twice.
export function mergePickerGgufVariants<V extends GgufVariantDetail>(
  cached: readonly V[],
  remote: readonly V[],
): V[] {
  const remoteByFile = new Map(
    remote
      .filter((v) => v.filename)
      .map((v) => [v.filename.toLowerCase(), v]),
  );
  const remoteByQuant = new Map(
    remote.map((v) => [v.quant.toLowerCase(), v]),
  );
  const merged = new Map<string, V>();
  const seen = new Set<V>();
  for (const local of cached) {
    const published =
      (local.filename
        ? remoteByFile.get(local.filename.toLowerCase())
        : undefined) ?? remoteByQuant.get(local.quant.toLowerCase());
    if (published) seen.add(published);
    // Keep the local quant key: the loaded badge and pin keys match it exactly.
    const row = withHubState(local, published);
    merged.set(local.quant.toLowerCase(), published
      ? { ...row, display_label: published.display_label ?? local.display_label }
      : row);
  }
  for (const v of remote) {
    if (!seen.has(v)) merged.set(v.quant.toLowerCase(), v);
  }
  return [...merged.values()];
}

export async function loadPickerGgufVariants<T extends GgufVariantsResponse>(
  list: (localOnly: boolean) => Promise<T>,
  options: {
    onDevice: boolean;
    canDiscoverRemote: () => boolean;
    signal?: AbortSignal;
  },
  onCached: (response: T) => void,
): Promise<T> {
  if (!options.onDevice) return list(false);

  let cached: T;
  try {
    cached = await list(true);
  } catch (error) {
    if (options.signal?.aborted || !options.canDiscoverRemote()) throw error;
    return list(false);
  }
  onCached(cached);
  // Discover even with All quantizations off: update badges need the Hub.
  if (options.signal?.aborted || !options.canDiscoverRemote()) {
    return cached;
  }

  try {
    const remote = await list(false);
    return {
      ...cached,
      variants: mergePickerGgufVariants(cached.variants, remote.variants),
      has_vision: cached.has_vision || remote.has_vision,
      default_variant: remote.default_variant ?? cached.default_variant,
      extras_pending: cached.extras_pending || remote.extras_pending,
    };
  } catch {
    return cached;
  }
}
