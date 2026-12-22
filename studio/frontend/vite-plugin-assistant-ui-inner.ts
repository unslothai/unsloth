// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { realpathSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
/** Vite's module ids use forward slashes on Windows too. */
const slashes = (file: string) => file.replaceAll("\\", "/");
const PACKAGES = slashes(realpathSync(path.resolve(HERE, "node_modules/@assistant-ui")));

/** assistant-ui files that its other files import by relative path, and what replaces them. */
export const ASSISTANT_UI_INNER: ReadonlyMap<string, string> = new Map(
  [
    ["tap/dist/hooks/tap-memo.js", "assistant-ui-tap-cells.ts"],
    ["tap/dist/hooks/tap-ref.js", "assistant-ui-tap-cells.ts"],
    ["tap/dist/hooks/tap-const.js", "assistant-ui-tap-cells.ts"],
    ["tap/dist/core/ResourceFiber.js", "assistant-ui-tap-fiber.ts"],
    ["core/dist/store/runtime-clients/message-runtime-client.js", "assistant-ui-message-client.ts"],
  ].map(([file, standIn]) => [`${PACKAGES}/${file}`, slashes(path.resolve(HERE, "src/lib", standIn))]),
);

/** The stand-in for a relative import inside assistant-ui; the stand-ins' own imports get upstream's file. */
export function assistantUiInner(id: string, importer: string | undefined): string | undefined {
  if (!importer || !id.startsWith(".")) return undefined;
  const from = slashes(importer);
  if (!from.startsWith(`${PACKAGES}/`)) return undefined;
  return ASSISTANT_UI_INNER.get(path.posix.join(path.posix.dirname(from), id));
}
