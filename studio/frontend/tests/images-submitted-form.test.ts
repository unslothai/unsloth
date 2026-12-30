// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";

import { submittedForm, withModelDefaults } from "../src/features/images/lib/submitted-form.ts";
import { readSrc } from "./helpers/kit.ts";

const atPress = { prompt: "a red kite", steps: 9, width: 1024, referenceImages: ["kite.png"] };

test("a picture that waits for its model is drawn from the form at the press, not from the next one", () => {
  const next = { prompt: "a blue ship", steps: 3, width: 640, referenceImages: ["ship.png"] };
  assert.deepEqual(submittedForm({ atPress, meanwhile: next }, next), atPress);
  assert.equal(submittedForm({ atPress, meanwhile: { ...atPress, prompt: "" } }, { ...atPress, prompt: "" }).prompt, "a red kite");
});

test("what the page sets when the model is ready stays, unless the person had changed that field", () => {
  assert.deepEqual(submittedForm({ atPress, meanwhile: atPress }, { ...atPress, steps: 4, width: 512 }), { ...atPress, steps: 4, width: 512 });
  const meanwhile = { ...atPress, prompt: "a blue ship", steps: 3 };
  assert.deepEqual(submittedForm({ atPress, meanwhile }, { ...meanwhile, width: 512 }), { ...atPress, width: 512 });
});

test("steps nobody chose are the loaded model's, also when the next picture already has its own", () => {
  const general = { steps: 9, guidance: 0 };
  const klein = { steps: 4, guidance: 1 };
  const press = { prompt: "a red kite", steps: 9, guidance: 3 };
  const waiting = { atPress: withModelDefaults(press, general, klein), meanwhile: { ...press, steps: 12 } };
  assert.deepEqual(submittedForm(waiting, waiting.meanwhile), { prompt: "a red kite", steps: 4, guidance: 3 });
});

const page = readSrc("features/images/images-page.tsx");

/** The effect of the page that contains `part`, run once with `scope`. */
function runEffect(part: string, scope: Record<string, unknown>) {
  const tree = ts.createSourceFile("page.tsx", page, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  let code = "";
  const visit = (node: ts.Node) => {
    if (ts.isCallExpression(node) && node.expression.getText(tree) === "useEffect" && node.getText(tree).includes(part))
      code = node.getText(tree);
    ts.forEachChild(node, visit);
  };
  visit(tree);
  assert.ok(code, part);
  const js = ts.transpileModule(code, { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText;
  const all = { ...scope, useEffect: (run: () => void) => run() };
  new Function(...Object.keys(all), js)(...Object.values(all));
}

test("Generate anyway draws the refused picture, not the one typed since", () => {
  const refused = { prompt: "a red kite", steps: 7 };
  const drawn: unknown[] = [];
  runEffect("shouldRunQueuedOversizedRetry(", {
    shouldRunQueuedOversizedRetry: ({ queued, busy }: { queued: boolean; busy: unknown }) => queued && busy === null,
    oversizedRetryQueued: refused,
    setOversizedRetryQueued: (next: unknown) => assert.equal(next, null),
    busy: null,
    oversizedOnce: { current: false },
    handleGenerateWithRecall: async (form: unknown) => void drawn.push(form),
  });
  assert.deepEqual(drawn, [refused]);
  assert.match(page, /setOversizedRetryQueued\(form\);/);
});

test("a picture refused for its LoRAs is drawn after the reload, unless other LoRAs were picked since", () => {
  const loras = [{ id: "org/style", weight: 1 }];
  const form = { prompt: "a red kite", loras };
  const reloads: unknown[] = [];
  const run = (now: unknown[]) =>
    runEffect("setLoraRefusal(null)", {
      loraRefusal: { message: "Load it again", form },
      setLoraRefusal: () => undefined,
      busy: null,
      tryLoras: true,
      loras: now,
      reloadWithLoras: (...args: unknown[]) => void reloads.push(args),
      offerLoraReload: () => assert.fail("the reload can run"),
    });
  run(loras);
  run([{ id: "org/other", weight: 1 }]);
  assert.deepEqual(reloads, [
    [true, form],
    [true, undefined],
  ]);
});

test("Generate reads the whole form from what was submitted", () => {
  const names = (text: string) => [...text.matchAll(/^ {2}(\w+):/gm)].map(([, name]) => name).sort();
  const type = names(page.slice(page.indexOf("type GenerateForm = {"), page.indexOf("type ImageLoadOptions =")));
  const start = page.indexOf("const generateForm = useMemo<GenerateForm>(");
  const memo = page.slice(start, page.indexOf("  );\n", start));
  const [values, deps] = [memo.slice(0, memo.indexOf("    [\n")), memo.slice(memo.indexOf("    [\n"))];
  const run = page.slice(page.indexOf("const form = submitted ?? generateForm;"), page.indexOf("    } = form;"));
  assert.ok(type.length > 30);
  for (const name of type) {
    assert.match(values, new RegExp(`\\b${name}\\b`), name);
    assert.match(deps, new RegExp(`\\b${name}\\b`), name);
    if (name !== "steps") assert.match(run, new RegExp(`\\b${name}\\b`), name);
  }
});

test("cancelling the load drops the picture that waits for it", () => {
  const unload = page.slice(page.indexOf("const handleUnload = useCallback("));
  const first = unload.slice(0, unload.indexOf("await "));
  assert.match(first, /pendingRecalledGeneration\.current = null;/);
  assert.match(page, /const handleCancelLoad = useCallback\(async \(\) => \{[^}]*await handleUnload\(\)/);
});
