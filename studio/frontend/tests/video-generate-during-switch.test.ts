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
  "holdForLoad", "releaseLoad", "returnToCloud", "revertPick", "dropResidentState", "abandonPick", "releaseHiddenPick", "beginPick", "runStagedLoad", "planLoad", "loadOrStage",
  "loadGgufRepoPick", "handleReapply", "switchingModel", "runHeld", "chooseH3Task", "cancelH3TaskChoice",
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
    cloudBeforePick: { current: "" }, quantRevert: { current: null }, stagedQuantRevert: { current: null }, pendingStagedLoad: { current: null },
    stagedLoadDeferred: { current: false }, pendingConsent: { current: null }, pendingStart: { current: null }, pickSeq: { current: 0 },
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
  const read = (name: string) => evaluate(DECLARED[name]!);
  const evaluate = (source: string) => {
    const { outputText } = ts.transpileModule(`const value = ${source};`, {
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
    run: (source: string) => evaluate(source)(),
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

test("a pick whose page is left before its load is taken back", async () => {
  for (const leaves of ["during the lookup", "before the load is refused"]) {
    const page = openPage();
    page.state.resolveDiffusionGgufFilename = async () => {
      if (leaves === "during the lookup") page.pickGuard.release();
      return "ltx-Q4_K_M.gguf";
    };
    page.state.loadOrStage = async () => {
      page.pickGuard.release();
      return false;
    };
    page.pick();
    assert.equal(await page.call("loadGgufRepoPick", "org/ltx-GGUF", null), false);
    assert.deepEqual([page.held(), page.form(), page.state.quantRevert.current], [false, [20, 5], null], leaves);
  }
  assert.equal(await openPage().call("loadOrStage", "org/ltx", { kind: "pipeline" }, "hub", 0), false);
  assert.doesNotMatch(PAGE, /!started [^\n]*pickGuard\.holds\(/);
});

test("a pick replaced by a newer one leaves the newer one's hold alone", async () => {
  const page = openPage({ resolveDiffusionGgufFilename: async () => "ltx-Q4_K_M.gguf" });
  page.state.loadOrStage = async () => {
    page.pickGuard.claim();
    page.call("holdForLoad", "newer");
    return false;
  };
  await page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  assert.deepEqual([page.state.pendingLoad?.notice, page.form()], ["newer", [8, 1]]);
});

const PLAN = { entries: [{}] };
function openDownloads(over: Scope = {}) {
  const loads: string[] = [];
  const page = openPage({
    SWITCHING_MODELS: "Switching models", gpuSelectionKey: () => "auto", videoLoraRefusal: () => null, pinnedPipelinePath() {},
    diffusionStagingEntries: (entries: unknown[]) => entries, stagedDownloadRepoId: () => "repo", stage() {},
    getVideoDownloadPlan: async () => PLAN, requestConsent: async () => ({}), readAllowOversizedLoad: () => false,
    needsOnlyAssets: () => true, h3TaskOfFile() {}, refusalOf: () => null, offersInstead: async () => null, offersOf: async () => null, agreedOffer: { current: null }, askedModelName: (repoId: string) => repoId,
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

test("Reapply drops a pick and holds Generate through its own download, and a declined one gives it back", async () => {
  const page = openDownloads();
  page.pick();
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

test("a file that leaves its H3 mode open asks for it once, and the answer keeps Load anyway", async () => {
  let retry: () => void = () => {};
  const asked: unknown[] = [];
  const page = openDownloads({
    oversizedLoadOnce: { current: false }, pendingH3Load: null,
    shouldOfferLoadAnyway: () => true, retryWhileCurrent: (_: unknown, run: () => void) => run,
    offerLoadAnyway: (_: string, run: () => void) => (retry = run),
    getVideoDownloadPlan: async (body: Scope) => {
      asked.push([body.h3_task, body.allow_oversized_load]);
      return { entries: [], h3_task_open: !body.h3_task, ...(!body.allow_oversized_load && { incompatible_reason: "too large" }) };
    },
  });
  page.state.currentLoadAdvanced = () => ({ allow_oversized_load: page.state.oversizedLoadOnce.current ? true : undefined });
  page.state.loadOrStageRef = { current: (...args: unknown[]) => page.call("loadOrStage", ...args) };
  const opts = { kind: "single_file", filename: "mine.safetensors" };
  assert.equal(await page.call("loadOrStage", "/models", opts, "local", page.pickGuard.claim()), false);
  assert.deepEqual([page.state.pendingH3Load, page.loads], [null, []]);
  retry();
  await new Promise(setImmediate);
  assert.deepEqual([page.state.pendingH3Load?.opts, page.loads], [opts, []]);
  page.call("chooseH3Task", "ref2va");
  await new Promise(setImmediate);
  assert.deepEqual(asked, [[undefined, undefined], [undefined, true], ["ref2va", true]]);
  assert.deepEqual([page.loads, page.state.pendingH3Load, page.state.oversizedLoadOnce.current], [["/models"], null, false]);
});

test("closing the H3 mode question takes the pick back, and a page left during the plan never asks", async () => {
  const over = { pendingH3Load: null, getVideoDownloadPlan: async () => ({ entries: [], h3_task_open: true }) };
  const opts = { kind: "single_file", filename: "mine.safetensors" };
  const page = openDownloads(over);
  page.pick();
  assert.equal(await page.call("loadOrStage", "/models", opts, "local", page.pickGuard.claim()), true);
  assert.ok(page.state.pendingH3Load);
  page.call("cancelH3TaskChoice");
  assert.deepEqual([page.state.pendingH3Load, page.held(), page.form(), page.loads], [null, false, [20, 5], []]);

  const left = openDownloads(over);
  left.pick();
  const planned = left.call("loadOrStage", "/models", opts, "local", left.pickGuard.claim());
  left.call("releaseHiddenPick");
  await planned;
  assert.deepEqual([left.state.pendingH3Load, left.held(), left.form(), left.loads], [null, false, [20, 5], []]);
});

test("another build taken in the download window keeps Generate held through its own download", async () => {
  const page = openDownloads({
    needsOnlyAssets: () => false, offersOf: async () => ({ picked: "fast" }),
    requestConsent: async () => ({ entries: PLAN.entries, offer: { kind: "gguf" } }),
  });
  let taken: Promise<boolean> | undefined;
  page.state.takeOfferRef = { current: () => {
    page.call("beginPick");
    taken = page.call("loadOrStage", "org/ltx-GGUF", { kind: "gguf" }, "hub", page.pickGuard.claim());
  } };
  assert.equal(await page.call("loadOrStage", "org/ltx", { kind: "pipeline" }, "hub", page.pickGuard.claim()), true);
  assert.equal(page.held(), true);
  assert.equal(await taken, true);
  assert.deepEqual([page.held(), page.state.pendingStagedLoad.current.repoId], [true, "org/ltx-GGUF"]);
});

test("another build refused in the download window takes the pick back", async () => {
  const page = openDownloads({
    needsOnlyAssets: () => false, offersOf: async () => ({ picked: "fast" }),
    requestConsent: async () => ({ entries: PLAN.entries, offer: { kind: "gguf" } }), takeOfferRef: { current() {} },
    resolveDiffusionGgufFilename: async () => "ltx-Q4_K_M.gguf",
  });
  assert.equal(await page.call("loadGgufRepoPick", "org/ltx-GGUF", null), false);
  assert.deepEqual([page.held(), page.form(), page.loads], [false, [20, 5], []]);
});

test("leaving the page ends a lookup or a plan at once, but not a download or a load", async () => {
  const never = () => new Promise(() => {});
  for (const stalled of [{ resolveDiffusionGgufFilename: never }, { getVideoDownloadPlan: never }]) {
    const page = openDownloads({ resolveDiffusionGgufFilename: async () => "ltx-Q4_K_M.gguf", ...stalled });
    void page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
    await new Promise(setImmediate);
    assert.equal(page.held(), true);
    let toasts = 1;
    page.state.pickToast = { dismissAll: () => (toasts = 0) };
    page.call("releaseHiddenPick");
    assert.deepEqual([page.held(), page.form(), toasts], [false, [20, 5], 0]);

    const loading = openDownloads({ resolveDiffusionGgufFilename: async () => "ltx-Q4_K_M.gguf", ...stalled, busy: "loading" });
    void loading.call("loadGgufRepoPick", "org/ltx-GGUF", null);
    await new Promise(setImmediate);
    loading.call("releaseHiddenPick");
    assert.equal(loading.state.pendingLoad, null);
  }
  const replaced = openDownloads();
  replaced.pick();
  await replaced.call("loadOrStage", "org/wan", { kind: "pipeline" });
  replaced.state.resolveDiffusionGgufFilename = never;
  void replaced.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  replaced.call("releaseHiddenPick");
  assert.deepEqual([replaced.held(), replaced.form()], [false, [20, 5]]);

  const page = openDownloads({ resolveDiffusionGgufFilename: async () => "ltx-Q4_K_M.gguf" });
  await page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  page.call("releaseHiddenPick");
  assert.deepEqual([page.held(), page.form()], [true, [8, 1]]);
  page.finishDownload();
  page.call("releaseHiddenPick");
  Object.assign(page.state, { busy: null, pendingStart: { current: Promise.resolve() } });
  page.call("releaseHiddenPick");
  assert.deepEqual([page.loads, page.form()], [["org/ltx-GGUF"], [8, 1]]);
  assert.match(PAGE, /if \(!active\) \{\s*releaseHiddenPick\(\);/);
  assert.match(PAGE, /\}, \[abandonPick, busy, pickGuard, pickToast\]\);/);
});

function planReapply() {
  let answer: (plan: unknown) => void = () => {};
  const page = openDownloads({
    getVideoDownloadPlan: () => new Promise((resolve) => (answer = resolve)),
    cancelSeq: { current: 0 }, pollTimer: { current: null }, lastLoadSig: { current: null }, dismissLoadToast() {},
  });
  page.call("handleReapply");
  return { page, answer: async (plan: unknown) => { answer(plan); await new Promise(setImmediate); } };
}

test("ejecting the model while Reapply is planned does not load it again", async () => {
  for (const plan of [PLAN, { entries: [] }]) {
    const { page, answer } = planReapply();
    page.call("dropResidentState");
    assert.equal(page.held(), false);
    await answer(plan);
    assert.deepEqual([page.loads, page.state.pendingStagedLoad.current, page.held()], [[], null, false]);
  }
});

test("a late plan of Reapply does not replace a newer GGUF pick", async () => {
  const { page, answer } = planReapply();
  page.state.resolveDiffusionGgufFilename = () => new Promise(() => {});
  void page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  await answer(PLAN);
  assert.deepEqual([page.held(), page.loads, page.state.pendingStagedLoad.current], [true, [], null]);
});

test("a download forgotten by a new sign-in takes its pick back", async () => {
  const page = openDownloads({ resolveDiffusionGgufFilename: async () => "ltx-Q4_K_M.gguf" });
  await page.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  assert.equal(page.held(), true);
  const reset = PAGE.match(/onReset: (\(\) => \{[^}]*\})/)?.[1] ?? "";
  page.run(reset);
  assert.deepEqual([page.held(), page.form(), page.state.pendingStagedLoad.current], [false, [20, 5], null]);

  // A newer pick waiting at its own download question is not the forgotten one.
  const newer = openDownloads({ requestConsent: () => new Promise(() => {}) });
  void newer.call("loadOrStage", "org/ltx", { kind: "pipeline" });
  await new Promise(setImmediate);
  const { current } = newer.state.pickSeq;
  newer.run(reset);
  assert.deepEqual([newer.held(), newer.state.pickSeq.current], [true, current]);

  // Nor is one whose file is looked up while the older download still runs.
  let found: (filename: string) => void = () => {};
  const looking = openDownloads({ resolveDiffusionGgufFilename: () => new Promise((resolve) => (found = resolve)) });
  await looking.call("loadOrStage", "org/wan", { kind: "pipeline" });
  const picked = looking.call("loadGgufRepoPick", "org/ltx-GGUF", null);
  looking.run(reset);
  assert.equal(looking.held(), true);
  found("ltx-Q4_K_M.gguf");
  assert.equal(await picked, true);
  assert.deepEqual([looking.held(), looking.state.pendingStagedLoad.current.repoId], [true, "org/ltx-GGUF"]);
});

test("a finished load, a cancelled download, and a new or abandoned pick each end the hold", () => {
  const cancelled = PAGE.slice(PAGE.indexOf("onCancelled: () => {\n      pickToast"), PAGE.indexOf("stagedLoadDeferred.current) return;"));
  assert.match(cancelled, /releaseLoad\(pendingStagedLoad\.current\?\.hold\);\s*pendingStagedLoad\.current = null;/);
  assert.match(PAGE, /setBusy\(null\);\s*quantRevert\.current\?\.commitRecipeClaim\?\.\(\);\s*quantRevert\.current = null;\s*setPickOnTrial\(false\);/);
  for (const end of ["beginPick", "abandonPick"]) {
    const page = openDownloads();
    page.call("holdForLoad", "older");
    page.call(end);
    assert.equal(page.held(), false, end);
  }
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
