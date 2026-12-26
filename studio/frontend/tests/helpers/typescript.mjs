// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import * as nodeModule from "node:module";
import { fileURLToPath } from "node:url";

nodeModule.enableCompileCache?.(
  fileURLToPath(new URL("../../node_modules/.cache/node-compile", import.meta.url)),
);

export default nodeModule.createRequire(import.meta.url)("@typescript/typescript6");
