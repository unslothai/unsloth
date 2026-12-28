// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import * as recipePrecision from "../../src/lib/recipe-precision.ts";
import { readSrc } from "./kit.ts";
import ts from "./typescript.mjs";

const source = readSrc("hooks/use-restored-precision.ts").replace(/^import [^;]*;$/gm, "").replace("export function", "function");
const { outputText } = ts.transpileModule(`${source}\nreturn useRestoredPrecision;`, {
  compilerOptions: { target: ts.ScriptTarget.ES2022 },
});

type Selects = { transformerQuant?: unknown; textEncoderQuant?: unknown; status?: unknown };

/** The pages' own hook over a form's two selects, under the names the pages use. */
export function restoredPrecisionOver(form: Selects) {
  const state: { value: unknown } = { value: null };
  let landed: unknown;
  let ref: { current: unknown } | null = null;
  const scope = {
    ...recipePrecision,
    useState: () => [state.value, (next: unknown) => (state.value = next)],
    useRef: (current: unknown) => (ref ??= { current }),
    useCallback: (fn: unknown) => fn,
    useEffect: (effect: () => void, deps?: unknown[]) => {
      if (deps?.[0] !== undefined && deps[0] === landed) return;
      if (deps) landed = deps[0];
      effect();
    },
  };
  const hook = new Function(...Object.keys(scope), outputText)(...Object.values(scope));
  // eslint-disable-next-line @typescript-eslint/no-explicit-any -- the hook runs untyped here
  const render = (): any =>
    hook(
      { transformerQuant: form.transformerQuant, textEncoderQuant: form.textEncoderQuant },
      (choice: Selects) => Object.assign(form, choice),
      form.status,
      (file: string) => file.replace(/\.gguf$/i, "").split("-").pop() ?? "",
    );
  render();
  return {
    showPrecisionOf: (...args: unknown[]) => (render(), render().showPrecisionOf(...args)),
    precisionFor: (...args: unknown[]) => (render(), render().precisionFor(...args)),
    reseedPrecision: (...args: unknown[]) => (render(), render().reseedPrecision(...args)),
    residentPrecision: () => (render(), render().residentPrecision),
  };
}
