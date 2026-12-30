// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { reloadedValue, shouldApplyModelDefaults } from "../src/features/generation-presets/preset-policy.ts";
import {
  VIDEO_DEFAULT_GEN,
  videoDefaultsFor as defaultsFor,
  videoDefaultsKeyFor,
} from "../src/features/media-catalog/recipes.ts";
import { savedSettingsFor } from "../src/features/media-catalog/saved-settings-store.ts";
import { explicitFamily } from "../src/features/model-picker/components/model-selector/family-override.ts";
import {
  heldVideoLoraSpecs,
  videoLoraKind,
  videoLoraSpecs,
  videoLoraStrengthOnly,
} from "../src/features/video/video-lora.ts";
import { videoReapplyTarget } from "../src/features/video/video-reapply.ts";
import * as loadedCheckpoint from "../src/lib/loaded-checkpoint.ts";
import * as recipePrecision from "../src/lib/recipe-precision.ts";
import { readSrc } from "./helpers/kit.ts";
import { seedServerRecipes } from "./helpers/media-recipes.ts";
import ts from "./helpers/typescript.mjs";

const { loadedCheckpointKey } = loadedCheckpoint;

seedServerRecipes();

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- page closure harness
type Scope = Record<string, any>;
type Load = { repoId: string; opts: Scope };

function openPage() {
  const path = "features/video/video-page.tsx";
  const tree = ts.createSourceFile(path, readSrc(path), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const renderDecls: string[] = [];
  const fnDecls: string[] = [];
  const renderBlocks: string[] = [];
  let modelEffect = "";
  const visit = (node: ts.Node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name)) {
      const name = node.name.text;
      if (/^(loadedModelId|loadedModelKey|bakedLoraSpecs|bakedLoraKey)$/.test(name)) renderDecls.push(`const ${node.getText(tree)};`);
      else if (/^(restoredClip|restoredClipLanded|pickRecipeSuperseded|applyVideoModelDefaults|handleReapply|chooseH3Task)$/.test(name)) fnDecls.push(`const ${node.getText(tree)};`);
    } else if (ts.isIfStatement(node) && node.expression.getText(tree) === "seededLoraKey !== bakedLoraKey") {
      renderBlocks.push(node.getText(tree));
    } else if (ts.isCallExpression(node) && node.expression.getText(tree) === "useEffect" && node.getText(tree).includes("prevLoadedModelRef.current = loadedModelKey")) {
      modelEffect = `const runModelEffect = ${node.arguments[0]!.getText(tree)};`;
    }
    ts.forEachChild(node, visit);
  };
  visit(tree);
  const src = `${fnDecls.join("\n")}\nfunction syncStatus() {\n${renderDecls.join("\n")}\n${renderBlocks.join("\n")}\n${modelEffect}\nrunModelEffect();\n}\nreturn { restoredClip, applyVideoModelDefaults, handleReapply, chooseH3Task, syncStatus };`;
  const { outputText } = ts.transpileModule(src, { compilerOptions: { target: ts.ScriptTarget.ES2022 } });

  let claimId = 0;
  let loaded: Load | null = null;
  const state: Scope = {
    status: { loaded: false }, steps: VIDEO_DEFAULT_GEN.steps, guidance: VIDEO_DEFAULT_GEN.guidance,
    flowShift: null, audioFlowShift: null, loraSelection: [], seededLoraKey: "|[]", pendingModelDefaults: null,
    pickOnTrial: false, familyOverride: "auto", quantRevert: { current: null }, modelSeeded: { current: false },
    familySeeded: { current: false }, prevLoadedModelRef: { current: null }, formerDefaults: { current: null },
    resolutionChosen: { current: false }, resolutionIntentRef: { current: [864, 480] },
    formSettings: { current: { ...VIDEO_DEFAULT_GEN } }, videoPresets: { storedRecipe: false },
    defaultSteps: undefined, defaultGuidance: undefined, defaultFlowShift: null, defaultAudioFlowShift: null,
    residentSteps: undefined, residentGuidance: undefined, fpsOptions: null, VIDEO_DEFAULT_GEN,
    useCallback: (fn: unknown) => fn, useMemo: (fn: () => unknown) => fn(), useRef: (v: unknown) => ({ current: v }),
    claimVideoRecipe: () => {
      const prev = claimId;
      const mine = ++claimId;
      return { commit() {}, release: () => void (claimId === mine && (claimId = prev)) };
    },
    videoFormClaimId: () => claimId, explicitFamily, savedSettingsFor, videoDefaultsFor: defaultsFor,
    videoDefaultsKeyFor, recommendedSettingsFor: () => null,
    showResolution: (size: [number, number]) => void (state.resolutionIntentRef.current = size),
    sameSettings: (a: Scope, b: Scope) => a.steps === b.steps && a.guidance === b.guidance,
    announceModelSettings: () => {}, ggufQuantLabel: (f: string) => f, shouldApplyModelDefaults, reloadedValue,
    setPickedFps: () => {}, heldVideoLoraSpecs, videoReapplyTarget, videoLoraKind, videoLoraSpecs,
    videoLoraStrengthOnly, looksLikeLocalPath: (s: string) => s.startsWith("/"),
    loadOrStage: async (repoId: string, opts: Scope) => { loaded = { repoId, opts }; return true; },
    abandonPick: () => {}, pendingH3Load: null, pickToast: { dismissAll() {} }, pickGuard: { cancel() {}, holds: () => true, isLatest: () => true },
    ...recipePrecision, ...loadedCheckpoint,
  };
  const scope = new Proxy(state, {
    has: (target, key) => typeof key === "string" && (key in target || !(key in globalThis)),
    get: (target, key: string) => {
      if (typeof key === "symbol" || key in target) return target[key];
      const field = key.match(/^set([A-Z])(.*)/);
      if (!field) return undefined;
      const name = field[1]!.toLowerCase() + field[2];
      return (next: unknown) => { target[name] = typeof next === "function" ? next(target[name]) : next; };
    },
  });
  const page = new Function("scope", `with (scope) { ${outputText} }`)(scope);
  return {
    state,
    pick(defaultsId: string, loadId = defaultsId) {
      state.formSettings.current = { steps: state.steps, guidance: state.guidance };
      state.quantRevert.current = { prev: null, steps: state.steps, guidance: state.guidance };
      page.applyVideoModelDefaults(defaultsId, "auto", loadId);
    },
    land(nextStatus: Scope) {
      state.status = { loaded: true, baked_lora_specs: [], ...nextStatus };
      state.defaultSteps = state.status.defaults?.steps;
      state.defaultGuidance = state.status.defaults?.guidance;
      state.defaultFlowShift = state.status.defaults?.flow_shift ?? null;
      state.defaultAudioFlowShift = state.status.defaults?.audio_flow_shift ?? null;
      state.residentSteps = state.defaultSteps;
      state.residentGuidance = state.defaultGuidance;
      state.quantRevert.current?.commitRecipeClaim?.();
      state.quantRevert.current = null;
      page.syncStatus();
    },
    restore(recipe: Scope) { page.restoredClip.current = { recipe, step: "waiting" }; },
    choose(repoId: string, task: string): Load | null {
      state.pendingH3Load = { repoId, opts: { kind: "pipeline" }, source: "hub", token: 1 };
      loaded = null;
      page.chooseH3Task(task);
      return loaded;
    },
    reapply(): Load | null { loaded = null; page.handleReapply(); return loaded; },
  };
}

const H3 = "MiniMaxAI/MiniMax-H3";
const H3_DEFAULTS = { steps: 20, guidance: 1, flow_shift: 12, audio_flow_shift: 3 };
const h3 = (h3_task: string, more: Scope = {}) => ({
  repo_id: H3, model_kind: "pipeline", h3_task, family: "minimax-h3", defaults: H3_DEFAULTS, ...more,
});
const LTX = "unsloth/LTX-2.5-GGUF";
const DEV = { steps: 30, guidance: 3, flow_shift: null, audio_flow_shift: null };
const DISTILLED = { ...DEV, steps: 8, guidance: 1 };
const ltx = (gguf_filename: string, defaults: Scope) => ({
  repo_id: LTX, model_kind: "gguf", gguf_filename, family: "ltx-2.5", defaults,
});

test("the other MiniMax-H3 mode starts with its own shifts and no LoRA of the first", () => {
  const page = openPage();
  page.pick(H3);
  page.land(h3("fl2va"));
  Object.assign(page.state, { flowShift: 18, audioFlowShift: 9, loraSelection: [{ id: "org/h3-fl2va-style", weight: 0.8 }] });
  page.pick(H3);
  assert.ok(page.state.pendingModelDefaults);
  page.land(h3("ref2va"));
  assert.deepEqual([page.state.flowShift, page.state.audioFlowShift, page.state.pendingModelDefaults], [12, 3, null]);
  assert.deepEqual(page.state.loraSelection, []);
  assert.equal(page.reapply()?.opts.loras, undefined);
});

test("the distilled checkpoint of a repository does not take the LoRA chosen for dev", () => {
  const page = openPage();
  page.pick(`${LTX}/ltx-2.5-22b-dev-Q4_K_M.gguf`, LTX);
  page.land(ltx("ltx-2.5-22b-dev-Q4_K_M.gguf", DEV));
  page.state.loraSelection = [{ id: "Lightricks/LTX-2.5/loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors", weight: 1 }];
  page.pick(`${LTX}/distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf`, LTX);
  page.land(ltx("distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf", DISTILLED));
  assert.deepEqual(page.state.loraSelection, []);
  assert.equal(page.reapply()?.opts.loras, undefined);
});

test("another precision of the same model keeps edited shifts and a chosen LoRA, and ends the pick", () => {
  const native = (quant: string) => h3("fl2va", {
    repo_id: "unsloth/MiniMax-H3-GGUF", model_kind: "gguf", gguf_filename: `minimax_h3_fl2va-${quant}.gguf`,
    resident_load_id: quant,
  });
  const page = openPage();
  page.pick("unsloth/MiniMax-H3-GGUF/minimax_h3_fl2va-Q4_K_M.gguf", "unsloth/MiniMax-H3-GGUF");
  page.land(native("Q4_K_M"));
  const chosen = [{ id: "org/h3-fl2va-style", weight: 0.8 }];
  Object.assign(page.state, { flowShift: 18, audioFlowShift: 9, loraSelection: chosen });
  page.pick("unsloth/MiniMax-H3-GGUF/minimax_h3_fl2va-Q8_0.gguf", "unsloth/MiniMax-H3-GGUF");
  page.land(native("Q8_0"));
  assert.deepEqual([page.state.flowShift, page.state.audioFlowShift], [18, 9]);
  assert.deepEqual(page.state.loraSelection, chosen);
  assert.equal(page.state.pendingModelDefaults, null);
});

test("the same model with a few-step LoRA moves only what was not edited", () => {
  const page = openPage();
  page.pick(H3);
  page.land(h3("fl2va"));
  const turbo = [{ id: "MiniMax-H3-4step-Turbo", weight: 1 }];
  Object.assign(page.state, { audioFlowShift: 6, loraSelection: turbo });
  assert.deepEqual(page.reapply()?.opts, { kind: "pipeline", h3Task: "fl2va", loras: turbo, filename: undefined, displayRepoId: undefined, baseRepo: undefined });
  page.land(h3("fl2va", { baked_lora_specs: turbo, defaults: { ...H3_DEFAULTS, steps: 4, flow_shift: 5, from_lora: true } }));
  assert.deepEqual([page.state.steps, page.state.flowShift, page.state.audioFlowShift], [4, 5, 6]);
  assert.deepEqual(page.state.loraSelection, turbo);
});

test("a restored clip's settings stay only with the mode that made it", () => {
  for (const [conditioning, chosen, kept] of [
    ["ref2va", "ref2va", true], ["ref2va", "fl2va", false], ["i2va", "fl2va", true], ["t2va", "ref2va", false],
  ] as const) {
    const page = openPage();
    page.land(h3(chosen === "fl2va" ? "ref2va" : "fl2va"));
    Object.assign(page.state, { steps: 33, flowShift: 18, audioFlowShift: 9 });
    page.restore({ model: H3, model_kind: "pipeline", conditioning, steps: 33, flow_shift: 18, audio_flow_shift: 9 });
    page.pick(H3);
    assert.equal(page.state.steps, 33);
    assert.equal(page.choose(H3, chosen)?.opts.h3Task, chosen);
    page.land(h3(chosen));
    assert.deepEqual(
      [page.state.steps, page.state.flowShift, page.state.audioFlowShift],
      kept ? [33, 18, 9] : [20, 12, 3],
      `${conditioning} clip, ${chosen} chosen`,
    );
  }
});

test("choosing the loaded mode again gives up the shifts of a clip of the other mode, not edited ones", () => {
  for (const [restored, shifts] of [[true, [12, 3]], [false, [18, 9]]] as const) {
    const page = openPage();
    page.land(h3("fl2va", { resident_load_id: "first" }));
    Object.assign(page.state, { flowShift: 18, audioFlowShift: 9 });
    if (restored) page.restore({ model: H3, model_kind: "pipeline", conditioning: "ref2va", steps: 33, flow_shift: 18, audio_flow_shift: 9 });
    page.pick(H3);
    page.choose(H3, "fl2va");
    page.land(h3("fl2va", { resident_load_id: "second" }));
    assert.deepEqual([page.state.steps, page.state.flowShift, page.state.audioFlowShift], [20, ...shifts]);
  }
});

test("one key per model of a repository, whatever its precision", () => {
  const key = (gguf_filename: string | null, h3_task?: string) =>
    loadedCheckpointKey({ loaded: true, repo_id: "org/video", gguf_filename, h3_task });
  for (const same of [
    ["ltx-2.5-22b-dev-Q4_K_M.gguf", "ltx-2.5-22b-dev-UD-Q4_K_XL.gguf", "ltx-2.5-22b-dev-BF16-00001-of-00002.gguf", "ltx-2.5-22b-dev-IQ4_XS-4.25bpw.gguf"],
    ["ltx-2.3-22b-distilled.safetensors", "ltx-2.3-22b-distilled-fp8.safetensors", "ltx-2.3-22b-distilled_fp8_e4m3fn_scaled.safetensors", "ltx-2.3-22b-distilled-bf16.safetensors"],
    ["Q4_K_M/wan2.2-ti2v-5b-Q4_K_M.gguf", "Q8_0\\Wan2.2-TI2V-5B-Q8_0.gguf"],
  ]) assert.equal(new Set(same.map((file) => key(file))).size, 1, same.join());
  const different = [
    "ltx-2.5-22b-dev-Q4_K_M.gguf", "distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf", "ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf",
    "ltx-2.3-22b-distilled-Q4_K_M.gguf", "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
    "minimax_h3_fl2va-Q4_K_M.gguf", "minimax_h3_ref2va-Q4_K_M.gguf", "wan2.2_ti2v_5B_fp8_scaled.safetensors",
  ];
  assert.equal(new Set(different.map((file) => key(file))).size, different.length);
  assert.notEqual(key(null, "fl2va"), key(null, "ref2va"));
  assert.equal(loadedCheckpointKey({ loaded: false, repo_id: "org/video" }), "");
});
