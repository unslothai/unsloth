// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

test("leaving the chat page calls the same hooks as before", () => {
  const src = readSrc("features/chat/runtime-provider.tsx");
  const body = ["useChatActive", "useInDetachedChat", "useChatShortcutsActive"]
    .map((name) => src.slice(src.indexOf(`export function ${name}(`)).split("\n}\n")[0]!.replace("export ", "") + "\n}")
    .join("\n");
  const { outputText } = ts.transpileModule(body, { compilerOptions: { target: ts.ScriptTarget.ES2022 } });
  const run = (active: boolean, detached: boolean) => {
    const calls: string[] = [];
    const answer = new Function(
      "useContext",
      "ChatActiveContext",
      "DetachedChatContext",
      `${outputText}; return useChatShortcutsActive();`,
    )((context: string) => (calls.push(context), context === "active" ? active : detached), "active", "detached");
    return { answer, calls };
  };
  for (const [active, detached] of [[true, false], [true, true], [false, false], [false, true]] as const)
    assert.deepEqual(run(active, detached), { answer: active && !detached, calls: ["active", "detached"] });
});
