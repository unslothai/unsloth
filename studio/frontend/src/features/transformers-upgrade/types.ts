// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface TransformersUpgradeInfo {
  model_type: string;
  pypi_version?: string | null;
  supported_in_pypi?: boolean;
  supported_in_main?: boolean;
  main_version?: string | null;
}

export type TransformersUpgradePhase = "consent" | "installing" | "error";

export interface TransformersUpgradeCheck {
  upgrade: TransformersUpgradeInfo | null;
  requiresTrustRemoteCode: boolean;
  customCodeFallback?: boolean;
  latestTierActive: boolean;
  forces16Bit: boolean;
  sidecarKeeps4Bit?: boolean;
  /** Installing would remove 4-bit resume. */
  installBreaksExactResume: boolean;
}

export interface ModelCachePin {
  preferLocalCache?: boolean;
  modelLocalPath?: string | null;
  modelSnapshotPath?: string | null;
  modelSnapshotRepoId?: string | null;
}
