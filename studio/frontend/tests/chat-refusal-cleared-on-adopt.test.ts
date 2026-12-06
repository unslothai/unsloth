// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Picking a LoRA GGUF alone is refused; picking the still-resident base afterwards adopts it without a
// load run, and the red refusal stayed in the chat header.

import assert from "node:assert/strict";
import test from "node:test";

import { readText } from "./helpers/kit.ts";

test("adopting the resident model clears an earlier load error", () => {
  const hook = readText("../src/features/chat/hooks/use-chat-model-runtime.ts");
  const start = hook.indexOf(
    "// Adopting completes the replacement without a load run; consume the inherited rollback.",
  );
  assert.ok(start > 0, "adopt branch not found");
  const adopt = hook.slice(start, hook.indexOf("return;", start));
  assert.match(
    adopt,
    /useChatRuntimeStore\.setState\(\{\s*modelsError: null,\s*lastModelLoadError: null,\s*\}\)/,
  );
});
