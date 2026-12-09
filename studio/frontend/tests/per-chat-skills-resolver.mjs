// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { existsSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";

import { resolve as resolveSettings } from "./store-settings-resolver.mjs";

const ROW_STUB = new URL(
  "./helpers/store-stubs/chat-history-storage.ts",
  import.meta.url,
).href;

const SKILLS_AUTH_STUB = new URL(
  "./helpers/store-stubs/skills-settings-http.ts",
  import.meta.url,
).href;

const SCENARIO_SCOPED = new Set([
  new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url)
    .href,
  new URL("../src/features/chat/stores/skills-switch-store.ts", import.meta.url)
    .href,
  new URL("../src/features/chat/api/skills-api.ts", import.meta.url).href,
  new URL("../src/features/chat/utils/qwen-params.ts", import.meta.url).href,
]);

const REFRESH_USAGE_STUB = new URL(
  "./helpers/store-stubs/skills-refresh-usage.ts",
  import.meta.url,
).href;

function firstExisting(base) {
  for (const candidate of [`${base}.ts`, `${base}/index.ts`, base]) {
    if (existsSync(candidate)) {
      return pathToFileURL(candidate).href;
    }
  }
  return null;
}

export function resolve(specifier, context, next) {
  if (specifier === "@/features/auth") {
    return next(SKILLS_AUTH_STUB, context);
  }
  if (specifier.endsWith("utils/chat-history-storage")) {
    return next(ROW_STUB, context);
  }
  if (specifier.endsWith("utils/refresh-context-usage")) {
    return next(REFRESH_USAGE_STUB, context);
  }
  const scenario = context.parentURL?.startsWith("file:")
    ? new URL(context.parentURL).searchParams.get("scenario")
    : null;
  if (scenario !== null && specifier.startsWith(".")) {
    const target = firstExisting(
      fileURLToPath(new URL(specifier, context.parentURL)),
    );
    if (target !== null && SCENARIO_SCOPED.has(target)) {
      return next(`${target}?scenario=${scenario}`, context);
    }
  }
  return resolveSettings(specifier, context, next);
}
