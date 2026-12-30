// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { pickReleasedWhileNewest } from "../src/features/images/lib/generate-gate.ts";
import { createPickGuard, runGgufRepoPick } from "../src/lib/diffusion-gguf-pick.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- page closure harness
type Scope = Record<string, any>;

const PATH = "features/video/video-page.tsx";
const PAGE = readSrc(PATH);
const WANTED = [
  "holdForLoad", "releaseLoad", "revertPick", "dropResidentState", "abandonPick", "beginPick", "runStagedLoad", "planLoad", "loadOrStage",
  "loadGgufRepoPick", "handleReapply", "switchingModel", "runHeld",
];

const DECLARED = (() => {
  const tree = ts.createSourceFile(PATH, PAGE, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const found: Record<string, string> = {};
  const visit = (node: ts.Node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && WANTED.includes(node.name.text))
      found[node.name.text] ??= node.initializer!.getText(tree);
    ts.forEachChild(node, visit);
  };
  visit(tree);
  return found;
})();

function openPage(over: Scope = {}) {
  const pickGuard = createPickGuard();
  const state: Scope = {
    steps: 20, guidance: 5, quant: null, familyOverride: "auto", pickOnTrial: false, pendingLoad: null, busy: null, hosted: null,
    recoveringVideo: false, addingRuns: false, readyToGenerate: true, status: { loaded: true }, loraSelection: [],
    quantRevert: { current: null }, stagedQuantRevert: { current: null }, pendingStagedLoad: { current: null },
    stagedLoadDeferred: { current: false }, pendingConsent: { current: null }, pickSeq: { current: 0 },
    pickRecipeSuperseded: { current: null }, restoredClip: { current: null }, resolutionIntentRef: { current: [832, 480] },
    modelSeeded: { current: true }, familySeeded: { current: true }, isMounted: { current: true },
    pickGuard, pickReleasedWhileNewest, runGgufRepoPick,
    pickToast: { dismiss() {}, dismissAll() {}, show: () => "toast", setPhase() {} },
    dismissLoadAnyway() {}, dismissModelSettings() {}, hfApiToken() {}, getHfToken() {},
    currentLoadAdvanced: () => ({}), currentMediaCatalog: () => ({ video: [] }), downloadRepoIdFor: () => "repo",
    videoReapplyTarget: () => ({ repoId: "org/wan", kind: "pipeline" }), videoLoraKind: () => false, looksLikeLocalPath: () => false,
    useCallback: (fn: unknown) => fn,
    ...over,
  };
  // As the real one: the form takes the new model's recipe while the pick is on trial.
  state.applyVideoModelDefaults = () => {
    Object.assign(state.quantRevert.current, { appliedSteps: 8, appliedGuidance: 1 });
    Object.assign(state, { steps: 8, guidance: 1, pickOnTrial: true });
  };
  const scope: Scope = new Proxy(state, {
    has: (target, key) => typeof key === "string" && (key in target || !(key in globalThis)),
    get: (target, key: string) => {
      if (typeof key === "symbol" || key in target) return target[key];
      if (key in DECLARED) return read(key);
      const field = key.match(/^set([A-Z])(.*)/);
      if (!field) return undefined;
      const name = field[1]!.toLowerCase() + field[2];
      return (next: unknown) => { target[name] = typeof next === "function" ? next(target[name]) : next; };
    },
  });
  const read = (name: string) => {
    const { outputText } = ts.transpileModule(`const value = ${DECLARED[name]};`, {
      compilerOptions: { target: ts.ScriptTarget.ES2022 },
    });
    return new Function("scope", `with (scope) { ${outputText} return value; }`)(scope);
  };
  return {
    state,
    pickGuard,
    pick: () => {
      state.quantRevert.current ??= { prev: null, steps: state.steps, guidance: state.guidance };
      state.applyVideoModelDefaults();
    },
    held: () => read("runHeld") as boolean,
    call: (name: string, ...args: unknown[]) => read(name)(...args),
    form: () => [state.steps, state.guidance],
  };
}

test("Generate is held from the pick until it is taken back, with no load running yet", () => {
  const page = openPage();
  assert.equal(page.held(), false);
  page.pick();
  assert.deepEqual([page.state.busy, page.form()], [null, [8, 1]]);
  assert.equal(page.held(), true);
  page.call("abandonPick");
  assert.deepEqual([page.held(), page.form()], [false, [20, 5]]);
});

test("a cloud model keeps Generate during a local pick", () => {
  const page = openPage({ hosted: { provider_name: "Cloud" } });
  page.pick();
  assert.equal(page.held(), false);
});

test("a load that lands ends the hold", () => {
  const ready = PAGE.slice(PAGE.indexOf('if (p.phase === "ready") {'), PAGE.indexOf('if (p.phase === "error") {'));
  assert.match(ready, /setBusy\(null\);[\s\S]*quantRevert\.current = null;\s*setPickOnTrial\(false\);/);
});

test("a GGUF pick whose page is left while its file is looked up hands back the pick before it", async () => {
  let found: (filename: string | null) => void = () => {};
  const page = openPage({ resolveDiffusionGgufFilename: () => new Promise((resolve) => (found = resolve)) });
  page.pick();
  const picked = page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  page.pickGuard.release();
  found("ltx-Q4_K_M.gguf");
  assert.equal(await picked, false);
  assert.deepEqual([page.held(), page.form(), page.state.quantRevert.current], [false, [20, 5], null]);
});

test("a load refused after the page was left hands the pick back", async () => {
  const page = openPage({ resolveDiffusionGgufFilename: async () => "ltx-Q4_K_M.gguf" });
  page.state.loadOrStage = async () => {
    page.pickGuard.release();
    return false;
  };
  await page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  assert.deepEqual([page.held(), page.form()], [false, [20, 5]]);
});

test("a pick replaced by a newer one leaves the newer one's hold alone", async () => {
  const page = openPage({ resolveDiffusionGgufFilename: async () => "ltx-Q4_K_M.gguf" });
  page.state.loadOrStage = async () => {
    page.pickGuard.claim();
    return false;
  };
  await page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  assert.deepEqual([page.held(), page.form()], [true, [8, 1]]);
});

test("a pick whose page is gone before its plan is asked for did not start", async () => {
  const page = openPage();
  const token = page.pickGuard.claim();
  page.pickGuard.release();
  assert.equal(await page.call("loadOrStage", "org/ltx", { kind: "pipeline" }, "hub", token), false);
});

test("every pick that did not start is taken back while it is the newest, page left or not", () => {
  assert.doesNotMatch(PAGE, /!started [^\n]*pickGuard\.holds\(/);
  assert.equal(PAGE.match(/!started [^\n]*pickGuard\.isLatest\(/g)?.length, 7);
});

test("Reapply during a pick drops it and reloads the resident model with its own settings", () => {
  const page = openPage();
  const loads: string[] = [];
  page.state.loadOrStage = async (repoId: string) => { loads.push(repoId); return true; };
  page.pick();
  page.call("handleReapply");
  assert.deepEqual([loads, page.held(), page.form()], [["org/wan"], false, [20, 5]]);
});

const PLAN = { entries: [{}] };
function openDownloads(over: Scope = {}) {
  const loads: string[] = [];
  const page = openPage({
    SWITCHING_MODELS: "Switching models", gpuSelectionKey: () => "auto", videoLoraRefusal: () => null, pinnedPipelinePath() {},
    diffusionStagingEntries: (entries: unknown[]) => entries, stagedDownloadRepoId: () => "repo", stage() {},
    getVideoDownloadPlan: async () => PLAN, requestConsent: async () => ({}), readAllowOversizedLoad: () => false,
    ...over,
  });
  page.state.handleLoadRef = { current: async (repoId: string) => {
    page.state.busy = "loading";
    loads.push(repoId);
    return true;
  } };
  return { ...page, loads, finishDownload: () => page.call("runStagedLoad", page.state.pendingStagedLoad.current) };
}

test("Generate is held while a GGUF pick's file is looked up, before the form changes", async () => {
  let found: (filename: string | null) => void = () => {};
  const page = openDownloads({ resolveDiffusionGgufFilename: () => new Promise((resolve) => (found = resolve)) });
  const picked = page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  assert.deepEqual([page.held(), page.form()], [true, [20, 5]]);
  found("ltx-Q4_K_M.gguf");
  assert.equal(await picked, true);
  assert.deepEqual([page.held(), page.form(), page.loads], [true, [8, 1], []]);
  page.finishDownload();
  assert.deepEqual([page.loads, page.state.pendingLoad], [["org/ltx-GGUF"], null]);
});

test("a GGUF pick with no file to load gives Generate back", async () => {
  const page = openDownloads({ resolveDiffusionGgufFilename: async () => null, toast: { error() {} } });
  await page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  assert.deepEqual([page.held(), page.form()], [false, [20, 5]]);
});

test("Reapply holds Generate through its own download, and a declined one gives it back", async () => {
  const page = openDownloads();
  page.call("handleReapply");
  assert.deepEqual([page.held(), page.state.pendingLoad.notice], [true, "Reloading the model"]);
  await new Promise(setImmediate);
  assert.ok(page.state.pendingStagedLoad.current);
  assert.deepEqual([page.held(), page.state.busy, page.form()], [true, null, [20, 5]]);
  page.finishDownload();
  assert.deepEqual([page.loads, page.state.pendingLoad], [["org/wan"], null]);

  const declined = openDownloads({ requestConsent: async () => null });
  declined.call("handleReapply");
  await new Promise(setImmediate);
  assert.equal(declined.held(), false);
});

test("a GGUF file found after Reapply does not replace the reload", async () => {
  let found: (filename: string | null) => void = () => {};
  const page = openDownloads({ resolveDiffusionGgufFilename: () => new Promise((resolve) => (found = resolve)) });
  const picked = page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  page.call("handleReapply");
  found("ltx-Q4_K_M.gguf");
  assert.equal(await picked, false);
  await new Promise(setImmediate);
  assert.deepEqual([page.held(), page.form(), page.state.pendingStagedLoad.current.repoId], [true, [20, 5], "org/wan"]);
});

test("Load anyway holds Generate again for the download it starts", async () => {
  let retry: () => void = () => {};
  const plans = [{ entries: [], incompatible_reason: "too large" }, PLAN];
  const page = openDownloads({
    getVideoDownloadPlan: async () => plans.shift(), shouldOfferLoadAnyway: () => true,
    retryWhileCurrent: (_: unknown, run: () => void) => run, offerLoadAnyway: (_: string, run: () => void) => (retry = run),
    oversizedLoadOnce: { current: false },
  });
  page.state.loadOrStageRef = { current: (...args: unknown[]) => page.call("loadOrStage", ...args) };
  assert.equal(await page.call("loadOrStage", "org/ltx", { kind: "pipeline" }, "hub", page.pickGuard.claim()), false);
  assert.equal(page.held(), false);
  retry();
  await new Promise(setImmediate);
  assert.ok(page.state.pendingStagedLoad.current);
  assert.equal(page.held(), true);
});

// Reapply and Load anyway start with no token of a pick.
for (const [name, start] of [
  ["Reapply", (page: Scope) => page.call("handleReapply")],
  ["Load anyway", (page: Scope) => page.call("loadOrStage", "org/wan", { kind: "pipeline" }, "hub", undefined)],
] as const) {
  const planning = () => {
    let answer: (plan: unknown) => void = () => {};
    const page = openDownloads({
      getVideoDownloadPlan: () => new Promise((resolve) => (answer = resolve)),
      cancelSeq: { current: 0 }, pollTimer: { current: null }, lastLoadSig: { current: null }, dismissLoadToast() {},
    });
    start(page);
    return { page, answer: async (plan: unknown) => { answer(plan); await new Promise(setImmediate); } };
  };

  test(`ejecting the model while ${name} is planned does not load it again`, async () => {
    for (const plan of [PLAN, { entries: [] }]) {
      const { page, answer } = planning();
      page.call("dropResidentState");
      await answer(plan);
      assert.deepEqual([page.loads, page.state.pendingStagedLoad.current, page.state.pendingLoad], [[], null, null]);
    }
  });

  test(`a late plan of ${name} does not replace a newer GGUF pick`, async () => {
    const { page, answer } = planning();
    let found: (filename: string | null) => void = () => {};
    page.state.resolveDiffusionGgufFilename = () => new Promise((resolve) => (found = resolve));
    const picked = page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
    await answer(PLAN);
    assert.deepEqual([page.held(), page.state.pendingStagedLoad.current], [true, null]);
    page.state.getVideoDownloadPlan = async () => PLAN;
    found("ltx-Q4_K_M.gguf");
    assert.equal(await picked, true);
    assert.deepEqual([page.held(), page.state.pendingStagedLoad.current.repoId], [true, "org/ltx-GGUF"]);
    page.finishDownload();
    assert.deepEqual(page.loads, ["org/ltx-GGUF"]);
  });
}

test("a load that ends late leaves the hold of the newer one alone, and a new pick drops a stale one", () => {
  const page = openDownloads();
  const older = page.call("holdForLoad", "older");
  const newer = page.call("holdForLoad", "newer");
  page.call("releaseLoad", older);
  assert.equal(page.state.pendingLoad, newer);
  page.call("beginPick");
  assert.equal(page.held(), false);
});

test("cancelling the download and ejecting the model end the hold", () => {
  const cancelled = PAGE.slice(PAGE.indexOf("onCancelled: () => {\n      pickToast"), PAGE.indexOf("stagedLoadDeferred.current) return;"));
  assert.match(cancelled, /releaseLoad\(pendingStagedLoad\.current\?\.hold\);\s*pendingStagedLoad\.current = null;/);
  const dropped = PAGE.slice(PAGE.indexOf("const dropResidentState = useCallback("));
  assert.match(dropped.slice(0, dropped.indexOf("}, [")), /setPendingLoad\(null\);/);
});

test("a pick saves the form as it is now, not as it was when the handler was made", () => {
  for (const name of ["loadGgufRepoPick", "handleModelSelect", "handleDeployVideoAdapter"]) {
    const start = PAGE.indexOf(`const ${name} = useCallback(`);
    assert.ok(start > 0, name);
    const body = PAGE.slice(start, PAGE.indexOf("\n  );", start));
    const deps = body.slice(body.lastIndexOf("\n    ["));
    assert.match(body, /\{ prev: quant, steps, guidance \}/, name);
    assert.match(deps, /\bsteps\b/, name);
    assert.match(deps, /\bguidance\b/, name);
  }
});
