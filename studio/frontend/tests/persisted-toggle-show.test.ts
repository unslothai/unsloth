// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

test("a shown value is not saved, and null shows the saved one again", () => {
  const source = readSrc("hooks/use-persisted-toggle.ts").replace(/^import [^;]*;$/gm, "").replace("export function", "function");
  const { outputText } = ts.transpileModule(`${source}\nreturn usePersistedToggle;`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  });
  const stored = new Map<string, string>([["k", "true"]]);
  let on: boolean | undefined;
  const hook = new Function("useState", "useCallback", "localStorage", outputText)(
    (init: () => boolean) => [(on ??= init()), (next: boolean) => (on = next)],
    (fn: unknown) => fn,
    {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => stored.set(key, value),
      removeItem: (key: string) => stored.delete(key),
    },
  );
  const page = () => {
    const [value, save, show] = hook("k");
    return { value, save, show };
  };
  assert.equal(page().value, true);
  page().show(false);
  assert.deepEqual([page().value, stored.get("k")], [false, "true"]);
  page().show(null);
  assert.equal(page().value, true);
  page().save(false);
  assert.deepEqual([page().value, stored.has("k")], [false, false]);
});

test("without a saved choice the toggle follows its fallback, and a choice against it is kept", () => {
  const source = readSrc("hooks/use-persisted-toggle.ts").replace(/^import [^;]*;$/gm, "").replace("export function", "function");
  const { outputText } = ts.transpileModule(`${source}\nreturn usePersistedToggle;`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  });
  const stored = new Map<string, string>();
  let chosen: boolean | null | undefined;
  const hook = new Function("useState", "useCallback", "localStorage", outputText)(
    (init: () => boolean | null) => [(chosen === undefined ? (chosen = init()) : chosen), (next: boolean | null) => (chosen = next)],
    (fn: unknown) => fn,
    {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => stored.set(key, value),
      removeItem: (key: string) => stored.delete(key),
    },
  );
  const value = (fallback: boolean) => hook("k", fallback)[0];
  assert.deepEqual([value(false), value(true)], [false, true]);
  hook("k", true)[1](false);
  assert.deepEqual([value(true), stored.get("k")], [false, "false"]);
  hook("k", true)[1](true);
  assert.deepEqual([value(true), stored.has("k")], [true, false]);
});
