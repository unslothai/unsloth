// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ModelCachePin,
  type TransformersUpgradeCheck,
  checkTransformersUpgrade,
  confirmTransformersUpgradeIfNeeded,
  upgradeInstallVersion,
  useTransformersUpgradeDialogStore,
} from "@/features/transformers-upgrade";

export interface TrainingTransformersUpgradeOutcome {
  proceed: boolean;
  error: string | null;
  forces16Bit: boolean;
  /** Pass this: gate fallback is false on fresh runs. */
  requiresTrustRemoteCode: boolean;
}

export interface TrainingTransformersUpgradeNotice {
  installVersion: string | null;
  fourBitUnavailable: boolean;
  installSwitchesTo16Bit: boolean;
}

export function trainingTransformersUpgradeNotice(
  check: TransformersUpgradeCheck,
  loadsIn4Bit: boolean,
): TrainingTransformersUpgradeNotice {
  const installVersion = upgradeInstallVersion(check.upgrade);
  const installable = installVersion !== null;
  return {
    installVersion,
    fourBitUnavailable: check.forces16Bit && loadsIn4Bit,
    installSwitchesTo16Bit:
      installable &&
      !check.forces16Bit &&
      !check.sidecarKeeps4Bit &&
      loadsIn4Bit,
  };
}

export function getTrainingTransformersUpgradeRequiredMessage(
  modelName: string,
): string {
  return `${modelName} is not supported yet by the installed transformers, and the newer release it needs was not installed. Start the run again to install it.`;
}

export function getTrainingTransformersUpgradeUnavailableMessage(
  modelName: string,
): string {
  return `${modelName} is not supported yet by the installed transformers, and no released transformers version supports it either: the architecture is only on the transformers development branch, whose version could not be checked right now. Try again in a few minutes to install it, or pick a model the installed transformers supports.`;
}

export function getTrainingResumeUpgradeWouldStrandMessage(
  modelName: string,
): string {
  return `${modelName} is not supported yet by the installed transformers, and installing the release it needs would permanently retire the 4-bit model load this checkpoint was attested with, so the resume would still fail. Start a new run on this model instead.`;
}

export async function confirmTrainingTransformersUpgrade({
  modelName,
  hfToken,
  modelCachePin,
  resumeRunId,
}: {
  modelName: string;
  hfToken?: string | null;
  /** The repo's config.json may differ from the snapshot's. */
  modelCachePin?: ModelCachePin;
  resumeRunId?: string | null;
}): Promise<TrainingTransformersUpgradeOutcome> {
  let check: TransformersUpgradeCheck;
  try {
    check = await checkTransformersUpgrade(modelName, hfToken, {
      ...modelCachePin,
      resumeRunId,
    });
  } catch {
    return {
      proceed: true,
      error: null,
      forces16Bit: false,
      requiresTrustRemoteCode: false,
    };
  }
  const requiresTrustRemoteCode = Boolean(check.requiresTrustRemoteCode);
  const customCodeFallback = check.customCodeFallback ?? requiresTrustRemoteCode;
  if (!check.upgrade) {
    return {
      proceed: true,
      error: null,
      forces16Bit: check.forces16Bit,
      requiresTrustRemoteCode,
    };
  }
  const installable = upgradeInstallVersion(check.upgrade) !== null;
  if (check.installBreaksExactResume) {
    if (customCodeFallback) {
      return {
        proceed: true,
        error: null,
        forces16Bit: false,
        requiresTrustRemoteCode,
      };
    }
    if (installable) {
      // Installing is irreversible and blocks 4-bit resume.
      return {
        proceed: false,
        error: getTrainingResumeUpgradeWouldStrandMessage(modelName),
        forces16Bit: false,
        requiresTrustRemoteCode,
      };
    }
  }

  const upgraded = await confirmTransformersUpgradeIfNeeded({
    modelName,
    upgrade: check.upgrade,
    trustRemoteCodeFallback: customCodeFallback,
    // No forceCancelActive: training can't answer "stop N chats".
  });
  const installRan = useTransformersUpgradeDialogStore.getState().installRan;
  if (
    useTransformersUpgradeDialogStore.getState().consumeServerUnloadedChat()
  ) {
    void import("@/features/chat")
      .then((chat) => chat.resyncInferenceStatusAfterServerModelChange())
      .catch(() => undefined);
  }
  if (!upgraded) {
    return {
      proceed: false,
      error: installable
        ? getTrainingTransformersUpgradeRequiredMessage(modelName)
        : getTrainingTransformersUpgradeUnavailableMessage(modelName),
      forces16Bit: false,
      requiresTrustRemoteCode,
    };
  }
  return {
    proceed: true,
    error: null,
    forces16Bit: installRan && !check.sidecarKeeps4Bit,
    requiresTrustRemoteCode,
  };
}
