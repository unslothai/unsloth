// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isRuntimeId } from "../../settings/api/llama-runtime-payload.ts";
import type { GpuIndexKind } from "../../../hooks/gpu-selection.ts";

export const RUNTIME_REVISION_PATTERN = /^[0-9a-f]{64}$/;
export type RuntimeIdentityWire = {
  llama_runtime_id?: string | null;
  llama_runtime_revision?: string | null;
  llama_runtime_stale?: boolean | null;
  requested_gpu_index_kind?: string | null;
};
export type LoadedRuntimeIdentity = {
  loadedLlamaRuntimeId: string | null;
  loadedLlamaRuntimeRevision: string | null;
  loadedLlamaRuntimeStale: boolean | null;
};
export function clearedRuntimeIdentityFields(): LoadedRuntimeIdentity {
  return {
    loadedLlamaRuntimeId: null,
    loadedLlamaRuntimeRevision: null,
    loadedLlamaRuntimeStale: null,
  };
}
/** Only the successful server response is authority; requested/persisted values are not evidence. */
export function loadedRuntimeIdentityFields(
  wire: RuntimeIdentityWire,
): LoadedRuntimeIdentity {
  const id = isRuntimeId(wire.llama_runtime_id) ? wire.llama_runtime_id : null;
  const revision =
    typeof wire.llama_runtime_revision === "string" &&
    RUNTIME_REVISION_PATTERN.test(wire.llama_runtime_revision)
      ? wire.llama_runtime_revision
      : null;
  if (!id) {
    return {
      ...clearedRuntimeIdentityFields(),
      loadedLlamaRuntimeStale:
        wire.llama_runtime_id != null || wire.llama_runtime_revision != null
          ? true
          : null,
    };
  }
  const named = id !== "default";
  return {
    loadedLlamaRuntimeId: id,
    loadedLlamaRuntimeRevision: revision,
    loadedLlamaRuntimeStale:
      named && (!revision || wire.llama_runtime_stale !== false)
        ? true
        : (wire.llama_runtime_stale ?? null),
  };
}
/** Never adopt a named resident by model name or profile ID alone. */
export function runtimeSelectionMatches(
  wire: RuntimeIdentityWire,
  selected: string | undefined,
  expectedRevision: string | undefined,
): boolean {
  if (
    wire.llama_runtime_id == null &&
    (wire.llama_runtime_revision != null || wire.llama_runtime_stale === true)
  ) {
    return false;
  }
  const resident = wire.llama_runtime_id ?? "default";
  const desired = selected ?? "default";
  if (!isRuntimeId(resident) || !isRuntimeId(desired) || resident !== desired) {
    return false;
  }
  if (desired === "default") {
    return true;
  }
  return (
    wire.llama_runtime_stale === false &&
    !!expectedRevision &&
    RUNTIME_REVISION_PATTERN.test(expectedRevision) &&
    wire.llama_runtime_revision === expectedRevision
  );
}
/** A response cannot substitute a different build for an explicitly selected one. */
export function assertLoadedRuntimeSelection(
  request: {
    llama_runtime_id?: string;
    expected_llama_runtime_revision?: string;
  },
  wire: RuntimeIdentityWire,
): void {
  const actual = wire.llama_runtime_id ?? "default";
  const desired = request.llama_runtime_id ?? actual;
  const expected =
    request.expected_llama_runtime_revision ??
    wire.llama_runtime_revision ??
    undefined;
  if (!runtimeSelectionMatches(wire, desired, expected)) {
    throw new Error(
      "The loaded llama.cpp runtime does not match the selected build. Reopen Run Settings and try again.",
    );
  }
}
function knownGpuIndexKind(kind: unknown): GpuIndexKind | null {
  return kind === "physical" || kind === "vulkan" || kind === "cuda_device" ? kind : null;
}
/** Named builds may not borrow Default's numeric device namespace. Keep unknown pins visible but not restorable. */
export function namedRuntimeGpuSelection(wire: RuntimeIdentityWire, ids: number[] | null): {
  ids: number[] | null;
  indexKind: GpuIndexKind | null;
} | undefined {
  if (wire.llama_runtime_id == null || wire.llama_runtime_id === "default") return undefined;
  return { ids, indexKind: ids?.length ? knownGpuIndexKind(wire.requested_gpu_index_kind) : null };
}

/** Restore exactly the observed named build and GPU pin or fail. Default retains its existing update behavior. */
export function namedRuntimeRestoreFields(state: LoadedRuntimeIdentity & {
  loadedGpuIds?: number[] | null;
  loadedGpuIndexKind?: GpuIndexKind | null;
}): {
  llama_runtime_id?: string;
  expected_llama_runtime_revision?: string;
  expected_gpu_index_kind?: GpuIndexKind;
} {
  const id = state.loadedLlamaRuntimeId;
  if (id === "default") {
    return { llama_runtime_id: "default" };
  }
  if (id === null && state.loadedLlamaRuntimeStale !== true) {
    return {};
  }
  if (
    !id ||
    !isRuntimeId(id) ||
    state.loadedLlamaRuntimeStale !== false ||
    !state.loadedLlamaRuntimeRevision ||
    !RUNTIME_REVISION_PATTERN.test(state.loadedLlamaRuntimeRevision)
  ) {
    throw new Error(
      "The original llama.cpp runtime is no longer available. Reload the model from Run Settings.",
    );
  }
  const kind = knownGpuIndexKind(state.loadedGpuIndexKind);
  if (state.loadedGpuIds?.length && !kind) {
    throw new Error("The original llama.cpp GPU pin has no verified index namespace. Reload from Run Settings.");
  }
  return {
    llama_runtime_id: id,
    expected_llama_runtime_revision: state.loadedLlamaRuntimeRevision,
    ...(state.loadedGpuIds?.length && kind ? { expected_gpu_index_kind: kind } : {}),
  };
}
