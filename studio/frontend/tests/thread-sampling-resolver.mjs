// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Re-instantiates SCENARIO_SCOPED modules per ?scenario=N so each ordering gets a fresh store.
import { existsSync, readFileSync } from "node:fs";
import * as nodeModule from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

import { resolve as resolveSettings } from "./store-settings-resolver.mjs";

const ROW_STUB = new URL(
  "./helpers/store-stubs/chat-history-storage.ts",
  import.meta.url,
).href;

const SCENARIO_SCOPED = new Set([
  new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url)
    .href,
  new URL("../src/features/chat/utils/qwen-params.ts", import.meta.url).href,
]);

function firstExisting(base) {
  for (const candidate of [`${base}.ts`, `${base}/index.ts`, base]) {
    if (existsSync(candidate)) {
      return pathToFileURL(candidate).href;
    }
  }
  return null;
}

export function resolve(specifier, context, next) {
  if (specifier.endsWith("utils/chat-history-storage")) {
    return next(ROW_STUB, context);
  }
  const scenario = context.parentURL?.startsWith("file:")
    ? new URL(context.parentURL).searchParams.get("scenario")
    : null;
  if (scenario !== null && specifier.startsWith(".")) {
    // Relative resolution drops the parent's query, so this is the plain path.
    const target = firstExisting(
      fileURLToPath(new URL(specifier, context.parentURL)),
    );
    if (target !== null && SCENARIO_SCOPED.has(target)) {
      return next(`${target}?scenario=${scenario}`, context);
    }
  }
  return resolveSettings(specifier, context, next);
}

const stripped = new Map();

/** Node strips types once per URL, so without this every scenario strips the whole store again. */
export function load(url, context, next) {
  const file = url.split("?")[0];
  // stripTypeScriptTypes is Node 22.13+.
  if (!SCENARIO_SCOPED.has(file) || !nodeModule.stripTypeScriptTypes) return next(url, context);
  let source = stripped.get(file);
  if (source === undefined) {
    source = nodeModule.stripTypeScriptTypes(readFileSync(fileURLToPath(file), "utf8"));
    stripped.set(file, source);
  }
  return { format: "module", source, shortCircuit: true };
}
