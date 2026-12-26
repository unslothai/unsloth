// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import * as store from "./store-settings-resolver.mjs";

const NO_CONTEXT_COUNT = "data:text/javascript,export const refreshContextUsage = async () => undefined;";

export function resolve(specifier, context, next) {
  if (specifier === "@/features/auth") {
    return next(new URL("./helpers/auth-stub.mjs", import.meta.url).href, context);
  }
  if (specifier.endsWith("/refresh-context-usage")) return next(NO_CONTEXT_COUNT, context);
  return store.resolve(specifier, context, next);
}
