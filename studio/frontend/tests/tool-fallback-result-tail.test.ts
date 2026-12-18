// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const PATH = "components/assistant-ui/tool-fallback.tsx";
const source = readSrc(PATH);

test("Used-tool args and results mount through ToolResultOutput (#20376)", () => {
  assert.match(source, /import \{ ToolResultOutput \} from "\.\/tool-result-output"/);
  assert.match(
    source,
    /function ToolFallbackArgs[\s\S]*?<ToolResultOutput text=\{argsText\} \/>/,
  );
  assert.match(
    source,
    /function ToolFallbackResult[\s\S]*?<ToolResultOutput text=\{resultText\} \/>/,
  );
  assert.doesNotMatch(
    source,
    /aui-tool-fallback-result-content[\s\S]{0,80}\{resultText\}/,
  );
});
