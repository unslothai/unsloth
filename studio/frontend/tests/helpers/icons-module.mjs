// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// `import "@hugeicons/core-free-icons"` loads 6,000 files, seconds of CPU in every test process
// that reaches one icon. The package's CommonJS build is a single file with the same exports, but
// `import` would scan its 7 MB for their names, so a small module names them and requires it.
import { existsSync, mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

export const ICONS = "@hugeicons/core-free-icons";

const require = createRequire(import.meta.url);
let modulePath;

/** Path of the module to import instead of the icon package, written once per installed version. */
export function iconsModulePath() {
  if (modulePath) return modulePath;
  const { version } = require(`${ICONS}/package.json`);
  const directory = fileURLToPath(new URL("../../node_modules/.cache/test-modules/", import.meta.url));
  const file = `${directory}hugeicons-${version}.mjs`;
  if (!existsSync(file)) {
    const names = Object.keys(require(ICONS)).filter((name) => name !== "default");
    mkdirSync(directory, { recursive: true });
    // Test files run in parallel: write aside and rename, so none reads half a module.
    const partial = `${file}.${process.pid}.tmp`;
    writeFileSync(
      partial,
      `import { createRequire } from "node:module";\n` +
        `export const { ${names.join(", ")} } = createRequire(import.meta.url)("${ICONS}");\n`,
    );
    try {
      renameSync(partial, file);
    } catch (error) {
      // Windows refuses to replace a file another test already has open; that copy is the same.
      rmSync(partial, { force: true });
      if (!existsSync(file)) throw error;
    }
  }
  modulePath = file;
  return file;
}

export function iconsModuleUrl() {
  return pathToFileURL(iconsModulePath()).href;
}
