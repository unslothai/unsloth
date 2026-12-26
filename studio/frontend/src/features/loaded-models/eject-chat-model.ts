// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { unloadResident } from "../api-monitor/unload-resident.ts";

export type ResidentChatModel = {
  checkpoint: string;
  aliases: string[];
};

export type EjectChatModelDeps = {
  readResident: () => Promise<ResidentChatModel | null>;
  unload: (modelPath: string) => Promise<void>;
  matches: (left: string, right: string) => boolean;
  cachedRow?: boolean;
  readCached?: () => Promise<string[]>;
};

export type EjectChatModelResult = {
  unloadedAliases: string[];
  stillResident: string | null;
  replacedBy: string | null;
};

export async function ejectChatModel(
  target: string,
  deps: EjectChatModelDeps,
): Promise<EjectChatModelResult> {
  const seen: { resident: ResidentChatModel | null } = { resident: null };
  const { unloadedAliases, stillResident } = await unloadResident({
    readResident: async () => {
      const resident = await deps.readResident();
      seen.resident = resident;
      if (!resident) return null;
      const namesTarget = resident.aliases.some((alias) =>
        deps.matches(target, alias),
      );
      return namesTarget ? resident : null;
    },
    unload: deps.unload,
  });
  if (unloadedAliases.length > 0) {
    return { unloadedAliases, stillResident, replacedBy: null };
  }
  const holdsTarget = (names: string[] | undefined) =>
    names?.some((name) => deps.matches(target, name)) ?? false;
  // Re-read cached rows: unloading a name nobody holds still stops the active model's queues.
  const cachedNow = await deps.readCached?.().catch(() => undefined);
  if (cachedNow === undefined ? deps.cachedRow : holdsTarget(cachedNow)) {
    await deps.unload(target);
    const survived = holdsTarget(await deps.readCached?.());
    return {
      unloadedAliases: survived ? [] : [target],
      stillResident: survived ? target : null,
      replacedBy: null,
    };
  }
  return {
    unloadedAliases: [],
    stillResident: null,
    replacedBy: seen.resident?.checkpoint ?? null,
  };
}
