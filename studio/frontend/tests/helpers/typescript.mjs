// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The compiler is one 9 MB CommonJS file. `import` scans all of it for export names in every test
// process and recompiles it; `require` with Node's compile cache costs a third of that.
import * as nodeModule from "node:module";
import { fileURLToPath } from "node:url";

// Node 22.8+. An unwritable directory only leaves the cache off.
nodeModule.enableCompileCache?.(
  fileURLToPath(new URL("../../node_modules/.cache/node-compile", import.meta.url)),
);

export default nodeModule.createRequire(import.meta.url)("@typescript/typescript6");
