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

export type ResidentRunTarget = {
  checkpoint: string;
  ggufVariant: string | null;
  isGguf: boolean;
  onLlamaCpp: boolean;
  isLora: boolean;
  isDiffusion: boolean;
  loadId: string | null;
  nativePathToken: string | null;
  nativePathExpiresAtMs: number | null;
};

export function residentHasRunSettings(
  resident: ResidentRunTarget | null,
  nowMs: number = Date.now(),
): resident is ResidentRunTarget {
  if (!resident) {
    return false;
  }
  if (!resident.nativePathToken) {
    return !isNativeFileLabel(resident.checkpoint);
  }
  return !(resident.nativePathExpiresAtMs != null && nowMs >= resident.nativePathExpiresAtMs);
}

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
  // A standalone .gguf's quant is only a filename label; saving settings with it would make a second record.
  const standalone = isStandaloneGgufPath(model.checkpoint);
  const ggufVariant = standalone ? undefined : (model.quant ?? undefined);
  // HF cache settings live under the repo id.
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

export function checkpointNamesMonitor(
  checkpoint: string | null | undefined,
  monitorId: string,
): checkpoint is string {
  return Boolean(checkpoint?.trim()) && modelIdsMatch(publicModelId(checkpoint ?? ""), monitorId);
}

export function residentMatchesMonitor(
  resident: ResidentRunTarget | null,
  monitor: {
    id: string;
    ggufVariant: string | null;
    checkpoint?: string | null;
    served?: readonly { id: string; checkpoint?: string }[];
  },
  nowMs: number = Date.now(),
): boolean {
  const request = runSettingsRequest(resident, "", nowMs);
  if (request === null) {
    return false;
  }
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
  // An API auto-switch can rename the resident, so match the monitor's name through its served model.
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
