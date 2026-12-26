// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLayoutEffect, useState } from "react";

type Action = (...args: never[]) => unknown;
type ActionsOf<T> = { [K in keyof T as NonNullable<T[K]> extends Action ? K : never]: T[K] };

function createSteadyActions<T extends object>(latest: T) {
  const steady = Object.fromEntries(
    Object.entries(latest)
      .filter(([, action]) => typeof action === "function")
      .map(([key]) => [key, (...args: never[]) => (latest[key as keyof T] as Action)(...args)]),
  ) as ActionsOf<T>;
  return {
    steady,
    write: (next: T) => {
      latest = next;
    },
  };
}

/** The first render's functions, kept for every later render; each call runs the newest version. */
export function useSteadyActions<T extends object>(actions: T): ActionsOf<T> {
  const [store] = useState(() => createSteadyActions(actions));
  useLayoutEffect(() => store.write(actions), [store, actions]);
  return store.steady;
}
