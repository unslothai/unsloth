// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Real chat API and storage; only sign-in and modules a history read never calls are stubbed.
import { resolve as resolveBundler } from "./bundler-resolver.mjs";

const AUTH = new URL("./helpers/store-stubs/chat-search-auth.ts", import.meta.url).href;
const UNUSED = new Map([
  ["@/features/hf-auth", ["prepareHfTokenForUse"]],
  ["@/features/igpu-carveout", ["dismissCarveoutAdviceForModel", "showCarveoutAdvice"]],
  ["@/features/native-intents/api", ["consumeNativePathToken"]],
  ["@/features/settings/low-disk-check", ["checkDiskSpace"]],
  ["../utils/load-warning-toast", ["showLoadWarning"]],
]);

export function resolve(specifier, context, next) {
  if (specifier === "@/features/auth") return next(AUTH, context);
  const names = UNUSED.get(specifier);
  if (names) {
    const code = names.map((name) => `export function ${name}() {}`).join("\n");
    return next(`data:text/javascript,${encodeURIComponent(code)}`, context);
  }
  return resolveBundler(specifier, context, next);
}
