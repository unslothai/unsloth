// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";

import { Component, PureComponent, createRef, memo } from "react";

import ts from "./typescript.mjs";

export type StubElement = {
  type: unknown;
  props: Record<string, unknown>;
};

function resolveSibling(fromPath: string, specifier: string): URL {
  const base = new URL(specifier, pathToFileURL(fromPath));
  for (const suffix of [".ts", ".tsx", "/index.ts", "/index.tsx", ""]) {
    const candidate = new URL(base.href + suffix);
    if (existsSync(fileURLToPath(candidate))) return candidate;
  }
  throw new Error(`cannot resolve import "${specifier}" from ${fromPath}`);
}

const transpiled = new Map<string, { source: string; outputText: string }>();

function transpileCommonJs(path: string, source: string): string {
  const known = transpiled.get(path);
  if (known?.source === source) return known.outputText;
  const { outputText } = ts.transpileModule(source, {
    fileName: path,
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.CommonJS,
      jsx: ts.JsxEmit.ReactJSX,
      // TypeScript 6 defaults this on, which would wrap the stubs in __importDefault.
      esModuleInterop: false,
    },
  });
  transpiled.set(path, { source, outputText });
  return outputText;
}

// A module needs these while it loads, before a test can call anything; hooks stay the test's to stub.
const REACT_BASES: Record<PropertyKey, unknown> = { Component, PureComponent, createRef, memo };
const withReactBases = (stub: object) =>
  new Proxy(stub, { get: (react, name) => Reflect.get(react, name) ?? REACT_BASES[name] });

export function loadWithStubs<T>(
  moduleUrl: URL,
  stubs: Record<string, unknown>,
  options: { relativePassthrough?: boolean } = {},
): T {
  const path = fileURLToPath(moduleUrl);
  const source = readFileSync(path, "utf8")
    .replaceAll("import.meta.url", JSON.stringify(pathToFileURL(path).href))
    .replaceAll("import.meta.env", "({})");
  const outputText = transpileCommonJs(path, source);
  const loaded = { exports: {} as T };
  const requireStub = (specifier: string): unknown => {
    if (specifier === "react" && stubs.react) return withReactBases(stubs.react);
    if (specifier in stubs) return stubs[specifier];
    if (/(^|\/)i18n\/en\/surfaces(\.ts)?$/.test(specifier)) return {};
    // Opt-in, as unknown imports must throw.
    if (options.relativePassthrough && specifier.startsWith(".")) {
      return loadWithStubs(resolveSibling(path, specifier), stubs, options);
    }
    throw new Error(`no stub for import "${specifier}" in ${path}`);
  };
  new Function("require", "module", "exports", outputText)(
    requireStub,
    loaded,
    loaded.exports,
  );
  return loaded.exports;
}

export function stubJsxRuntime(): Record<string, unknown> {
  const jsx = (type: unknown, props: Record<string, unknown>): StubElement => ({
    type,
    props,
  });
  return { jsx, jsxs: jsx, Fragment: Symbol.for("Fragment") };
}
