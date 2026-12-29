// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { zustandCreate } from "./component-view.ts";

const PLAIN: Record<string, unknown> = {
  zustand: {
    create: (init?: Parameters<typeof zustandCreate>[0]) =>
      init ? zustandCreate(init) : zustandCreate,
  },
  "zustand/middleware": { persist: (init: unknown) => init },
};

export const loose = (
  stubs: Record<string, unknown>,
  near = false,
): Record<string, unknown> => {
  const some = (own: object) =>
    new Proxy(own, {
      get: (target, name: string) =>
        name in target
          ? target[name as keyof typeof target]
          : /^[A-Z][a-z]/.test(name)
            ? name
            : () => undefined,
    });
  return new Proxy(
    { ...PLAIN, ...stubs },
    {
      has: (target, name: string) =>
        name in target || !(near && name.startsWith(".")),
      get: (target, name: string) =>
        some((target[name] as object | undefined) ?? {}),
    },
  );
};
