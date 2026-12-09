// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Regenerates the backend prompt from the component library the renderer validates
// against. Run after changing library.ts: npm run gen:openui
import { writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { buildOpenUiPythonModule } from "../src/features/generative-ui/prompt.ts";

const here = dirname(fileURLToPath(import.meta.url));
const target = resolve(here, "../../backend/core/inference/openui_prompt.py");
const source = buildOpenUiPythonModule();
writeFileSync(target, source, "utf8");
console.log(`Wrote ${target} (${source.length} bytes)`);
