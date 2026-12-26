// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TransformersUpgradeCheck } from "../../src/features/transformers-upgrade/types";

export interface RecordedArgs {
  modelName?: unknown;
  upgrade?: unknown;
  trustRemoteCodeFallback?: unknown;
  forceCancelActive?: unknown;
  preferLocalCache?: unknown;
  modelLocalPath?: unknown;
  modelSnapshotPath?: unknown;
  modelSnapshotRepoId?: unknown;
  resumeRunId?: unknown;
}

export type StubUpgradeCheck = Omit<TransformersUpgradeCheck, "upgrade" | "installBreaksExactResume"> & {
  upgrade: unknown;
  installBreaksExactResume?: boolean;
};

export declare const calls: { name: string; args: RecordedArgs[] }[];

export declare const state: {
  checkResult: StubUpgradeCheck | Error;
  consentResult: boolean;
  /** An install ran; this forces 16-bit. */
  installRan: boolean;
  serverUnloadedChat: boolean;
};

export declare function resetStub(): void;

export declare function checkTransformersUpgrade(
  modelName: string,
  hfToken?: string | null,
  options?: unknown,
): Promise<unknown>;

export declare function confirmTransformersUpgradeIfNeeded(
  args: unknown,
): Promise<boolean>;

export declare function installLatestTransformers(): Promise<never>;

export declare const useTransformersUpgradeDialogStore: {
  getState(): {
    installRan: boolean;
    consumeServerUnloadedChat(): boolean;
  };
};

export declare function upgradeInstallVersion(upgrade: unknown): string | null;
