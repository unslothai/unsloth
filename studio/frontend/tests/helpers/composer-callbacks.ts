// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readSrc } from "./kit.ts";
import ts from "./typescript.mjs";

export const composerSource = readSrc("components/assistant-ui/thread.tsx");
const source = ts.createSourceFile("thread.tsx", composerSource, ts.ScriptTarget.Latest, true);

function callbackJs(label: string, matches: (call: ts.CallExpression) => boolean) {
  const callbacks: ts.Expression[] = [];
  function visit(node: ts.Node) {
    if (ts.isCallExpression(node) && matches(node)) callbacks.push(node.arguments[0]);
    ts.forEachChild(node, visit);
  }
  visit(source);
  assert.equal(callbacks.length, 1, `Expected one composer callback for ${label}`);
  return ts.transpileModule(`return (${callbacks[0].getText(source)});`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;
}

export function composerCallbackJs(name: string) {
  return callbackJs(name, ({ parent }) => ts.isVariableDeclaration(parent) && parent.name.getText(source) === name);
}

export function composerEffectJs(marker: string) {
  return callbackJs(marker, (call) => call.expression.getText(source) === "useEffect" && call.getText(source).includes(marker));
}

export function createCallback<T = () => void>(code: string, deps: object): T {
  return new Function(...Object.keys(deps), code)(...Object.values(deps));
}
