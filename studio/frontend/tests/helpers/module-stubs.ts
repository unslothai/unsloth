// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Kept out of kit.ts so only tests that need it load the TypeScript compiler.

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";

import ts from "./typescript.mjs";
import * as gpuSelection from "../../src/hooks/gpu-selection.ts";
import * as runtimePayload from "../../src/features/settings/api/llama-runtime-payload.ts";
import * as runtimeIdentity from "../../src/features/chat/lib/llama-runtime-identity.ts";
import * as runtimeEvents from "../../src/features/settings/api/llama-runtime-events.ts";

// Use the real side-effect-free value modules, not mocks that hide new policy.
// All other new imports still require explicit test stubs.
const pureValueModules = new Map<string, unknown>([
  [new URL("../../src/hooks/gpu-selection.ts", import.meta.url).href, gpuSelection],
  [new URL("../../src/features/settings/api/llama-runtime-payload.ts", import.meta.url).href, runtimePayload],
  [new URL("../../src/features/chat/lib/llama-runtime-identity.ts", import.meta.url).href, runtimeIdentity],
  [new URL("../../src/features/settings/api/llama-runtime-events.ts", import.meta.url).href, runtimeEvents],
]);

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

/** Tests reload the same module for fresh state; only its evaluation has to repeat. */
function transpileCommonJs(path: string, source: string): string {
  const known = transpiled.get(path);
  if (known?.source === source) return known.outputText;
  const { outputText } = ts.transpileModule(source, {
    fileName: path,
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.CommonJS,
      jsx: ts.JsxEmit.ReactJSX,
      // TypeScript 6 turns this on by default, which would wrap the stubs in __importDefault.
      esModuleInterop: false,
    },
  });
  transpiled.set(path, { source, outputText });
  return outputText;
}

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
    if (specifier in stubs) return stubs[specifier];
    if (specifier === "@/hooks/gpu-selection") return gpuSelection;
    if (specifier === "@/features/settings/api/llama-runtime-events") return runtimeEvents;
    if (specifier.startsWith(".") && /(?:gpu-selection|llama-runtime-(?:identity|payload|events))(?:\.ts)?$/.test(specifier)) {
      const resolved = resolveSibling(path, specifier).href;
      if (pureValueModules.has(resolved)) return pureValueModules.get(resolved);
    }
    // Registers English surface strings as a side effect; stubbed modules translate through stubs.
    if (/(^|\/)i18n\/en\/surfaces(\.ts)?$/.test(specifier)) return {};
    // Opt-in so unrelated new imports do not break tests; off by default to keep the throw.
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
