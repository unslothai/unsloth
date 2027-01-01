// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  discardRemoteCodeDownload,
  getRemoteCodeScan,
} from "../api/remote-code-api";
import { useRemoteCodeConsentDialogStore } from "../stores/remote-code-consent-dialog-store";
import type { RemoteCodeScan } from "../types";

interface ConfirmArgs {
  modelName: string;
  request?: typeof import("@/features/auth").authFetch;
  active?: () => boolean;
  hfToken?: string | null;
  preferLocalCache?: boolean;
  modelLocalPath?: string | null;
  modelSnapshotPath?: string | null;
  modelSnapshotRepoId?: string | null;
  requiresTrustRemoteCode?: boolean;
  onApprove: (fingerprint: string | null) => void;
}

export async function confirmRemoteCodeIfNeeded({
  modelName,
  request,
  active,
  hfToken,
  preferLocalCache,
  modelLocalPath,
  modelSnapshotPath,
  modelSnapshotRepoId,
  requiresTrustRemoteCode,
  onApprove,
}: ConfirmArgs): Promise<boolean> {
  let scan: RemoteCodeScan;
  try {
    scan = await getRemoteCodeScan(modelName, hfToken, {
      request,
      preferLocalCache,
      modelLocalPath,
      modelSnapshotPath,
      modelSnapshotRepoId,
    });
  } catch (error) {
    if (modelSnapshotPath) {
      throw error;
    }
    scan = {
      blockCause: null,
      blockSource: "Hugging Face",
      blockTarget: null,
      requiresTrustRemoteCode: Boolean(requiresTrustRemoteCode),
      approvable: true,
      maxSeverity: null,
      fingerprint: null,
      findings: [],
      findingsSummary: "",
      scanned: true,
      codeSources: [],
      modelName,
      createdByScan: false,
      scanCreatedRepos: [],
      unsafeFiles: [],
      securityBlocked: false,
      alreadyApproved: false,
      provider: null,
    };
  }

  if (active && !active()) return false;
  // auto_map models hit the dialog, so the flag is only set via approval.
  if (!scan.requiresTrustRemoteCode && scan.unsafeFiles.length === 0) {
    return true;
  }

  if (
    scan.alreadyApproved &&
    scan.unsafeFiles.length === 0 &&
    !scan.securityBlocked
  ) {
    onApprove(scan.fingerprint);
    return true;
  }

  const confirmed = await useRemoteCodeConsentDialogStore
    .getState()
    .requestConsent(scan);
  if (active && !active()) return false;
  if (!confirmed) {
    // A LoRA scan downloads adapter and base.
    const toPurge =
      scan.scanCreatedRepos.length > 0
        ? scan.scanCreatedRepos
        : scan.createdByScan
          ? [scan.modelName]
          : [];
    for (const repo of toPurge) void discardRemoteCodeDownload(repo, request);
    return false;
  }
  onApprove(scan.fingerprint);
  return true;
}
