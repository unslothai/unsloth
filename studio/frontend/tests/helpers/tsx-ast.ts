// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Kept out of kit.ts so only JSX-wiring tests pay for loading the TypeScript compiler.

import ts from "@typescript/typescript6";
import { readSrc } from "./kit.ts";

export function productionFunctions(path: string, names: string[]): string {
  const source = ts.createSourceFile(path, readSrc(path), ts.ScriptTarget.Latest, true);
  const declarations = names.map((name) => {
    const node = source.statements.find(
      (statement) => ts.isFunctionDeclaration(statement) && statement.name?.text === name,
    );
    if (!node) throw new Error(`Missing production function ${name}`);
    return node.getText(source);
  });
  return ts.transpileModule(declarations.join("\n"), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;
}

export const openingTag = (node: ts.Node): ts.JsxOpeningLikeElement | null => {
  if (ts.isJsxSelfClosingElement(node)) return node;
  if (ts.isJsxElement(node)) return node.openingElement;
  return null;
};
