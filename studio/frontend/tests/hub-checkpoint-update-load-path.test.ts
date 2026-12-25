// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "./helpers/typescript.mjs";

const text = readFileSync(
  new URL("../src/features/hub/inventory/api.ts", import.meta.url),
  "utf8",
);
const source = ts.createSourceFile(
  "api.ts",
  text,
  ts.ScriptTarget.Latest,
  true,
);
const declaration = source.statements.find(
  (node): node is ts.FunctionDeclaration =>
    ts.isFunctionDeclaration(node) &&
    node.name?.text === "checkCheckpointUpdate",
);
assert.ok(declaration, "checkCheckpointUpdate must exist");
const body = ts.transpileModule(
  declaration.getText(source).replace(/^export /, ""),
  {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  },
).outputText;

async function requestedUrl(repoId: string, loadId: string): Promise<string> {
  let url = "";
  const build = new Function(
    "authFetch",
    "withHubTimeout",
    "parseJsonOrThrow",
    "hubTokenHeader",
    "GGUF_VARIANTS_TIMEOUT_MS",
    `${body}\nreturn checkCheckpointUpdate;`,
  );
  const check = build(
    async (u: string) => {
      url = u;
      return {};
    },
    (_ms: number, run: (signal: AbortSignal) => Promise<unknown>) =>
      run(new AbortController().signal),
    async () => ({ update_available: false }),
    () => ({}),
    1,
  );
  await check(repoId, undefined, loadId);
  return url;
}

test("a load id that differs from the repo id only in case is not sent as a load path", async () => {
  const url = await requestedUrl("Org/Model-MLX", "org/model-mlx");
  assert.doesNotMatch(url, /load_path=/);
});

test("a pinned snapshot path is still sent as the load path", async () => {
  const url = await requestedUrl(
    "Org/Model-MLX",
    "/cache/models--Org--Model-MLX/snapshots/abc",
  );
  assert.match(url, /load_path=/);
});
