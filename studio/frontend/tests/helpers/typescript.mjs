// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// `require`, not `import`: ESM import scans the 9 MB CommonJS compiler for its export names in every process.
import * as nodeModule from "node:module";
import { fileURLToPath } from "node:url";

// Node 22.8+. An unwritable directory only leaves the cache off.
nodeModule.enableCompileCache?.(
  fileURLToPath(new URL("../../node_modules/.cache/node-compile", import.meta.url)),
);

export default nodeModule.createRequire(import.meta.url)("@typescript/typescript6");
