// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Plugin } from "vite";
import { splitEnglish } from "./src/i18n/en/split.ts";
import { en } from "./src/i18n/locales/en.ts";
import type { MessageTree } from "./src/i18n/types.ts";

// src/i18n/en/startup.ts and surfaces.ts compute their strings from locales/en.ts, which would
// put the whole catalog on the startup path. The build swaps each for its literal strings.

export function startupModule(startup: MessageTree): string {
  return `export const enStartup = ${JSON.stringify(startup)};\n`;
}

export function surfacesModule(surfaces: MessageTree): string {
  return [
    'import { addEnglishMessages } from "../english.ts";',
    `export const enSurfaces = ${JSON.stringify(surfaces)};`,
    "addEnglishMessages(enSurfaces);",
    "",
  ].join("\n");
}

export function englishSplit(): Plugin {
  const { startup, surfaces } = splitEnglish(en);
  return {
    name: "unsloth:english-split",
    apply: "build",
    enforce: "pre",
    transform(_code, id) {
      const file = id.split("?")[0]?.replaceAll("\\", "/") ?? "";
      if (file.endsWith("/src/i18n/en/startup.ts")) {
        return { code: startupModule(startup), map: null };
      }
      if (file.endsWith("/src/i18n/en/surfaces.ts")) {
        return { code: surfacesModule(surfaces), map: null };
      }
      return null;
    },
  };
}
