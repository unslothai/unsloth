// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useMemo } from "react";
import { shallow } from "zustand/shallow";
import { useRecipeStudioStore } from "../stores/recipe-studio";
import type { NodeConfig } from "../types";
import {
  type AvailableVariableEntry,
  getAvailableVariableEntries,
} from "../utils/variables";

type Configs = Record<string, NodeConfig>;

function namesSelector(pick: (configs: Configs) => string[]) {
  let seen: Configs | null = null;
  let names: string[] = [];
  return ({ configs }: { configs: Configs }) => {
    if (configs !== seen) {
      seen = configs;
      const next = pick(configs);
      if (!shallow(names, next)) names = next;
    }
    return names;
  };
}

/** Names from all steps, the same array until one of them changes: typing in one step does not redraw the others. */
export function useConfigNames(pick: (configs: Configs) => string[]): string[] {
  return useRecipeStudioStore(useMemo(() => namesSelector(pick), [pick]));
}

export function useAvailableVariableEntries(
  currentId: string,
): AvailableVariableEntry[] {
  const keys = useConfigNames(
    useCallback(
      (configs: Configs) =>
        getAvailableVariableEntries(configs, currentId).map(
          ({ source, name }) => `${source}:${name}`,
        ),
      [currentId],
    ),
  );
  return useMemo(
    () =>
      keys.map((key) => {
        const end = key.indexOf(":");
        return {
          source: key.slice(0, end) as AvailableVariableEntry["source"],
          name: key.slice(end + 1),
        };
      }),
    [keys],
  );
}
