// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  isNativeFileLabel,
  isStandaloneGgufPath,
  modelIdsMatch,
  publicModelId,
  withoutNamedQuant,
} from "@/features/hub/lib/model-identity";
import { cachedRepoConfigId } from "@/features/model-picker/model-config/model-identity";
// eslint-disable-next-line no-restricted-imports -- The barrel pulls in React components, which node tests cannot load.
import {
  type ModelConfigHandoffRequest,
  modelConfigTarget,
  modelConfigTargetIsResident,
} from "@/features/model-picker/model-config/model-config-handoff";

/** The resident model as Chat's runtime holds it: the same fields Chat's own reload sends. */
export type ResidentRunTarget = {
  checkpoint: string;
  ggufVariant: string | null;
  isGguf: boolean;
  /** False for a GGUF on another engine, which has no llama-server slots. */
  onLlamaCpp: boolean;
  isLora: boolean;
  isDiffusion: boolean;
  loadId: string | null;
  nativePathToken: string | null;
  nativePathExpiresAtMs: number | null;
};

/** Run can only apply settings while access to the resident model is still valid. */
export function residentHasRunSettings(
  resident: ResidentRunTarget | null,
  nowMs: number = Date.now(),
): resident is ResidentRunTarget {
  if (!resident) {
    return false;
  }
  // A file-picked model reloads only through a live file token, so there is nothing to apply the change to.
  if (!resident.nativePathToken) {
    return !isNativeFileLabel(resident.checkpoint);
  }
  return !(resident.nativePathExpiresAtMs != null && nowMs >= resident.nativePathExpiresAtMs);
}

/** Only a llama-server load reports slots to the monitor; the diffusion runner gets no --parallel. */
export function residentHasSlotsSetting(
  resident: ResidentRunTarget | null,
  nowMs: number = Date.now(),
): resident is ResidentRunTarget {
  return (
    residentHasRunSettings(resident, nowMs) &&
    resident.onLlamaCpp &&
    !resident.isDiffusion
  );
}

/** Open the loaded model's settings with Advanced visible for this visit. */
export function runSettingsRequest(
  resident: ResidentRunTarget | null,
  requestId: string,
  nowMs: number = Date.now(),
): ModelConfigHandoffRequest | null {
  if (!residentHasRunSettings(resident, nowMs)) {
    return null;
  }
  return {
    requestId,
    id: resident.checkpoint,
    focus: "advanced",
    standalone: true,
    meta: {
      source: "local",
      isLora: resident.isLora,
      loadId: resident.loadId,
      // Keyed by bare path, as Chat keys it (residentModelConfigTarget).
      ggufVariant: isStandaloneGgufPath(resident.checkpoint)
        ? undefined
        : (resident.ggufVariant ?? undefined),
      nativePathToken: resident.nativePathToken ?? undefined,
      nativePathExpiresAtMs: resident.nativePathExpiresAtMs,
      isGguf: resident.isGguf,
      isDiffusion: resident.isDiffusion,
      isDownloaded: true,
    },
  };
}

export function keptRunSettingsRequest(
  model: { checkpoint: string; quant: string | null },
  requestId: string,
): ModelConfigHandoffRequest {
  // A standalone .gguf's quant is a filename label; saved without it (residentModelConfigTarget), else a second record.
  const standalone = isStandaloneGgufPath(model.checkpoint);
  const ggufVariant = standalone ? undefined : (model.quant ?? undefined);
  // An HF cache snapshot keeps its settings under the repo id: open that record, load the snapshot.
  const repoId = cachedRepoConfigId(model.checkpoint, ggufVariant);
  return {
    requestId,
    id: repoId ?? withoutNamedQuant(model.checkpoint, ggufVariant),
    focus: "advanced",
    standalone: true,
    meta: {
      source: repoId ? "hub" : "local",
      ...(repoId ? { loadId: model.checkpoint } : {}),
      isLora: false,
      ggufVariant,
      isGguf: standalone || model.quant != null,
      isDownloaded: true,
    },
  };
}

/** Opens the resident's Run settings on Parallel Slots, so Run saves and reloads as it does there. */
export function slotsSettingsRequest(
  resident: ResidentRunTarget | null,
  requestId: string,
  nowMs: number = Date.now(),
): ModelConfigHandoffRequest | null {
  const request = runSettingsRequest(resident, requestId, nowMs);
  return request && residentHasSlotsSetting(resident, nowMs)
    ? { ...request, focus: "parallelSlots" }
    : null;
}

/** The monitor names a local load by its public id, never its path (`_monitor_active_model`). */
export function checkpointNamesMonitor(
  checkpoint: string | null | undefined,
  monitorId: string,
): checkpoint is string {
  return Boolean(checkpoint?.trim()) && modelIdsMatch(publicModelId(checkpoint ?? ""), monitorId);
}

/** Residency test; a stale quant fails it. A local load matches through the server's resident checkpoint. */
export function residentMatchesMonitor(
  resident: ResidentRunTarget | null,
  monitor: {
    id: string;
    ggufVariant: string | null;
    /** The server's resident checkpoint: the path Chat holds for a local load. */
    checkpoint?: string | null;
    /** Every loaded model; the resident one can be a kept slot, so a name two models share is ambiguous. */
    served?: readonly { id: string; checkpoint?: string }[];
  },
  nowMs: number = Date.now(),
): boolean {
  const request = runSettingsRequest(resident, "", nowMs);
  if (request === null) {
    return false;
  }
  // The settings key drops a standalone file's quant; residency still compares the loaded one.
  const target = modelConfigTarget(request.id, {
    ...request.meta,
    ggufVariant: resident?.ggufVariant ?? undefined,
  });
  const isResident = (selectedId: string): boolean =>
    modelConfigTargetIsResident({
      target,
      selectedId,
      activeGgufVariant: monitor.ggufVariant,
    });
  // An API request can rename the resident (auto-switch records its name), so the monitor's name
  // may only reach the server's resident through the served model it labels.
  const named = (monitor.served ?? []).filter((served) => modelIdsMatch(served.id, monitor.id));
  return (
    isResident(monitor.id) ||
    (named.length === 1 &&
      monitor.checkpoint != null &&
      named[0].checkpoint === monitor.checkpoint &&
      isResident(monitor.checkpoint)) ||
    (checkpointNamesMonitor(monitor.checkpoint, monitor.id) &&
      (monitor.served ?? []).filter(
        (served) =>
          modelIdsMatch(served.id, monitor.id) ||
          checkpointNamesMonitor(served.checkpoint ?? served.id, monitor.id),
      ).length <= 1 &&
      isResident(monitor.checkpoint))
  );
}
