// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readSrc } from "./kit.ts";
import { openingTag } from "./tsx-ast.ts";
import ts from "./typescript.mjs";

/** Takes any call and any property, and gives itself back. */
const anything: unknown = new Proxy(() => undefined, {
  get: (_, name) => {
    if (name === "then") return undefined;
    if (name === Symbol.toPrimitive) return () => "";
    if (name === Symbol.iterator) return () => [][Symbol.iterator]();
    return anything;
  },
  apply: () => anything,
});

function find(
  path: string,
  wanted: (node: ts.Node) => ts.Node | undefined,
): string {
  const file = ts.createSourceFile(
    path,
    readSrc(path),
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  );
  const walk = (node: ts.Node): ts.Node | undefined =>
    wanted(node) ?? ts.forEachChild(node, walk);
  const found = walk(file);
  if (!found) throw new Error(`not in ${path}`);
  return found.getText(file);
}

function run<T>(code: string, scope: Record<string, unknown>): T {
  const { outputText } = ts.transpileModule(`return (${code});`, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.None,
      alwaysStrict: false,
    },
  });
  const names = new Proxy(scope, {
    has: (_, name) => name in scope || !(name in globalThis),
    get: (_, name) =>
      name === Symbol.unscopables
        ? undefined
        : name in scope
          ? scope[name as string]
          : anything,
  });
  return new Function("names", `with (names) { ${outputText} }`)(names) as T;
}

/** A handler of a page too large to render, with the parts of the page the test is about. */
export const handler = <T>(
  path: string,
  name: string,
  scope: Record<string, unknown>,
): T =>
  run(
    find(path, (node) => {
      if (
        !ts.isVariableDeclaration(node) ||
        node.name.getText() !== name ||
        !node.initializer
      )
        return undefined;
      const made = node.initializer;
      return ts.isCallExpression(made) ? made.arguments[0] : made;
    }),
    scope,
  );

/** The effect of such a page that has these words in it. */
export const effect = (
  path: string,
  words: string,
  scope: Record<string, unknown>,
): (() => unknown) =>
  run(
    find(path, (node) =>
      ts.isCallExpression(node) &&
      node.expression.getText() === "useEffect" &&
      node.arguments[0].getText().includes(words)
        ? node.arguments[0]
        : undefined,
    ),
    scope,
  );

/** What a page passes to one of its elements. */
export const passed = <T>(
  path: string,
  element: string,
  name: string,
  scope: Record<string, unknown>,
): T =>
  run(
    find(path, (node) => {
      const tag = openingTag(node);
      if (tag?.tagName.getText() !== element) return undefined;
      const prop = tag.attributes.properties.find(
        (one) => ts.isJsxAttribute(one) && one.name.getText() === name,
      );
      const value =
        prop && ts.isJsxAttribute(prop) ? prop.initializer : undefined;
      return value && ts.isJsxExpression(value) ? value.expression : undefined;
    }),
    scope,
  );
