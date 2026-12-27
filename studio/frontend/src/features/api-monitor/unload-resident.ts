// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ResidentModel = {
  checkpoint: string;
  aliases: string[];
};

export type UnloadResidentDeps = {
  readResident: () => Promise<ResidentModel | null>;
  confirmUnload?: (checkpoint: string) => Promise<boolean>;
  unload: (checkpoint: string) => Promise<void>;
};

export type UnloadResidentResult = {
  declined?: boolean;
  unloadedAliases: string[];
  stillResident: string | null;
};

// An auto-switch can make /unload a 200 no-op.
export const UNLOAD_RESIDENT_PASSES = 2;

export async function unloadResident(
  deps: UnloadResidentDeps,
  passes: number = UNLOAD_RESIDENT_PASSES,
): Promise<UnloadResidentResult> {
  const unloadedAliases: string[] = [];
  let resident = await deps.readResident();
  for (let pass = 0; pass < passes && resident !== null; pass += 1) {
    if (deps.confirmUnload && !(await deps.confirmUnload(resident.checkpoint))) {
      return { unloadedAliases, stillResident: resident.checkpoint, declined: true };
    }
    await deps.unload(resident.checkpoint);
    unloadedAliases.push(...resident.aliases);
    resident = await deps.readResident();
  }
  return { unloadedAliases, stillResident: resident?.checkpoint ?? null };
}
