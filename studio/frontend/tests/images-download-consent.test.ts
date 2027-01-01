// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import type { DiffusionDownloadPlan, DiffusionLoadRequest } from "../src/features/images/api.ts";
import type {
  ImageDownloadChoice,
  ImageDownloadPlan,
} from "../src/components/image-download-consent-dialog.tsx";
import type { useImageDownloadConsent } from "../src/features/images/image-download-consent.tsx";
import { pickReleasedWhileNewest } from "../src/features/images/lib/generate-gate.ts";
import type { DownloadOffer } from "../src/features/media-catalog/download-offers.ts";
import { createPickGuard } from "../src/lib/diffusion-gguf-pick.ts";
import {
  askedModelName,
  canChooseImageEncoder,
  diffusionStagingEntries,
  needsOnlyAssets,
  pinnedPipelinePath,
  stagedDownloadLabel,
} from "../src/lib/diffusion-pipeline-load-target.ts";
import { leadingEnginePlan } from "../src/features/images/lib/engine-choice.ts";
import { loadedSpeedControls } from "../src/features/images/lib/loaded-controls.ts";
import { toolNeedsNative } from "../src/features/images/workflows.ts";
import { readSrc } from "./helpers/kit.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
const { isFilesNotHereRefusal, isLoadCancelled, loadRequestError } = await import("../src/lib/multi-model-refusal.ts");

type Consent = Parameters<ReturnType<typeof useImageDownloadConsent>["requestConsent"]>[0];
type Settings = Partial<DiffusionLoadRequest>;
const repo = "unsloth/Qwen-Image-2.1-GGUF";
const gguf = { kind: "gguf", filename: "Q4.gguf" };
const checkpoint = { repo_id: repo, gguf_filename: gguf.filename, files: [gguf.filename], bytes: 10, checkpoint: true };
const companion = { repo_id: "unsloth/Qwen-Image-2.1-FP8", gguf_filename: null, files: ["vae/model.safetensors"], bytes: 2, checkpoint: false };
const encoder = { ...companion, files: ["Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"], bytes: 9_300_000_000 };
const cached = { reused_text_encoder: "fp8" } as const;

const offer = (kind: "fast_fp8" | "gguf", repoId: string, more = {}) =>
  ({ kind, repoId, loadKind: kind === "gguf" ? "gguf" : "pipeline", title: "", note: "", best: false, needsCard: false, ...more }) as DownloadOffer;
const FAST = offer("fast_fp8", "unsloth/Qwen-Image-2.1");
const GGUF = offer("gguf", repo, { filename: gguf.filename, quant: "Q4" });

// Execute the page callback with a fake backend, staged-download manager and dialog.
const source = readSrc("features/images/images-page.tsx");
const outputText = callbackBody("loadOrStage");

// Only the function handed to useCallback: its dependency list may name callbacks these tests never reach.
function callbackBody(name: string) {
  const tree = ts.createSourceFile("images-page.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  let callback = "";
  function find(node: ts.Node) {
    if (ts.isVariableDeclaration(node) && node.name.getText(tree) === name
      && node.initializer && ts.isCallExpression(node.initializer)) {
      callback = node.initializer.arguments[0].getText(tree);
    }
    ts.forEachChild(node, find);
  }
  find(tree);
  assert.ok(callback, `${name} is no longer a callback of the Images page`);
  return ts.transpileModule("return " + callback, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  }).outputText;
}

function setup(
  plan: Partial<DiffusionDownloadPlan>,
  options: {
    advanced?: Settings;
    downloadOnly?: boolean;
    weighs?: boolean;
    planError?: boolean;
    agreed?: string;
    upgradeReady?: Promise<void>;
    second?: () => Promise<Partial<DiffusionDownloadPlan>>;
    choose?: (request: Consent) => Promise<ImageDownloadChoice | null>;
    engineFor?: () => string | undefined;
    forced?: string | null;
    workflow?: string;
    nativeOnly?: Record<string, string[]>;
  } = {},
) {
  const prompts: Consent[] = [];
  const loads: Settings[] = [];
  const plans: Settings[] = [];
  const targets: string[] = [];
  const staged: ImageDownloadPlan["entries"][] = [];
  const errors: string[] = [];
  const notifications: string[] = [];
  const refusals: unknown[] = [];
  const engines: object[] = [];
  const taken: DownloadOffer[] = [];
  const agreedOffer = { current: options.agreed ?? null };
  const pendingStagedLoad = { current: null as { advanced: Settings } | null };
  const pickGuard = createPickGuard();
  const noOp = () => {};
  const scope = {
    modelSelectionAction: options.downloadOnly ? "download" : "load",
    oversizedLoadOnce: { current: false },
    pendingConsent: { current: null },
    pickSeq: { current: 0 },
    pendingStagedLoad,
    dropDeploy: noOp,
    pendingLoadEntries: { current: null },
    stagedLoadDeferred: { current: false },
    stagedQuantRevert: { current: null },
    quantRevert: { current: null },
    stagedPlan: { current: null },
    downloadOnlyPlans: { current: [] },
    queuedDownloadKeys: () => new Set(),
    planKey: JSON.stringify,
    pickGuard,
    pickReleasedWhileNewest,
    offerLoadAnyway: noOp,
    dismissLoadAnyway: noOp,
    dropRefusedLoras: (error: unknown) => refusals.push(error),
    revertPick: noOp,
    pickToast: {
      dismiss: (id?: string) => { if (id) notifications.push("dismiss"); },
      dismissAll: noOp,
      show: () => { notifications.push("prepare"); return "pick"; },
      setPhase: (_id: string, phase: string) => notifications.push(phase),
    },
    pickComponentFiles: () => null,
    currentLoadAdvanced: () => options.advanced ?? {},
    isRetiredCopySnapshot: () => false,
    sendsEngine: () => true,
    engineFor: options.engineFor ?? (() => "auto"),
    engineSelection: { current: { forced: options.forced ?? null } },
    toolEngine: { current: { workflow: options.workflow ?? "create", nativeOnly: options.nativeOnly } },
    toolNeedsNative,
    weighsEngines: () => options.weighs ?? false,
    leadingEnginePlan,
    downloadRepoIdFor: () => repo,
    currentMediaCatalog: () => ({ image: [] }),
    withSettledVramBudget: (run: () => unknown) => run(),
    requestDownloadPlan: async (_repo: string, _opts: unknown, advanced: Settings) => {
      targets.push(_repo);
      plans.push(advanced);
      if (options.planError) throw new Error("Hub unavailable");
      if (_repo === "other/repo") return { entries: [checkpoint], total_bytes: checkpoint.bytes };
      if (plans.length === 2 && options.second) return options.second();
      if (plans.length === 2) {
        await options.upgradeReady;
        return { entries: [encoder], total_bytes: encoder.bytes };
      }
      return { entries: [], total_bytes: 0, ...plan };
    },
    requestConsent: async (request: Consent) => {
      notifications.push("prompt");
      prompts.push(request);
      return options.choose ? options.choose(request) : { ...request, upgrade: false };
    },
    askedModelName,
    canChooseImageEncoder,
    needsOnlyAssets,
    refusalOf: () => null,
    offersInstead: async () => null,
    agreedOffer,
    takeOfferRef: { current: (offer: DownloadOffer) => { taken.push(offer); } },
    offersOf: (pick: { kind?: string }, planOf: NonNullable<Consent["offers"]>["planOf"]) => ({
      offers: [FAST, GGUF],
      picked: pick.kind === "gguf" ? "gguf" : "fast_fp8",
      planOf,
    }),
    engineModelKey: (id: string, file: string) => `${id}|${file}`,
    setEngineChoices: (update: (all: object) => object) => { engines.push(update({})); },
    readEngineChoices: () => ({}),
    withEngineChoice: (_all: object, key: string, engine: string) => ({ [key]: engine }),
    diffusionStagingEntries,
    pinnedPipelinePath,
    stagedDownloadLabel,
    setPlannedPrecisionOptions: noOp,
    gpuSelectionKey: noOp,
    VramBudgetSaveError: class extends Error {},
    toast: { error: (message: string) => errors.push(message), info: noOp },
    stage: (entries: ImageDownloadPlan["entries"]) => staged.push(entries),
    handleLoadRef: { current: async (_repo: string, _opts: unknown, advanced: Settings) => {
      loads.push(advanced);
      return true;
    } },
  };
  const run = new Function(...Object.keys(scope), outputText)(...Object.values(scope));
  return { run, loads, plans, targets, prompts, staged, errors, notifications, refusals, engines, taken, agreedOffer, pendingStagedLoad, pickGuard, consent: scope.pendingConsent as { current: AbortController | null } };
}

test("a fully cached Images pick still offers the verified encoder choice before loading", async () => {
  const flow = setup({ ...cached, entries: [] });
  assert.equal(await flow.run(repo, gguf), true);
  assert.equal(flow.prompts.length, 1);
  assert.equal(flow.staged.length, 0);
  assert.equal(flow.loads.length, 1);
  assert.deepEqual(flow.notifications, ["prepare", "dismiss", "prompt"]);
  assert.equal(flow.loads[0].require_cached_text_encoder, "fp8");
  assert.equal(flow.loads[0].text_encoder_quant, undefined);
  assert.equal(flow.loads[0].local_files_only, true);
});

test("selecting INT8 replans the same settings, stages only the accepted files and pins the load", async () => {
  const flow = setup({ ...cached, entries: [companion] }, {
    advanced: { gpu_ids: [1], memory_mode: "balanced" },
    choose: async ({ getUpgrade }) => {
      assert.ok(getUpgrade);
      return { ...await getUpgrade(), upgrade: true };
    },
  });
  await flow.run(repo, gguf);
  assert.deepEqual(flow.plans[1], { ...flow.plans[0], text_encoder_quant: "int8" });
  assert.deepEqual(flow.staged, [diffusionStagingEntries([encoder], repo, gguf)]);
  assert.deepEqual(flow.notifications, ["prepare", "dismiss", "prompt", "prepare", "downloading"]);
  assert.equal(flow.loads.length, 0);
  assert.deepEqual(flow.pendingStagedLoad.current?.advanced, {
    ...flow.plans[1], require_cached_text_encoder: "int8", local_files_only: true, download_dir: "",
  });
});

test("the engine taken in the window is the one that loads, and it is kept for the file", async () => {
  const native = { ...companion, repo_id: repo, files: ["vae.safetensors"], bytes: 1 };
  const flow = setup({ entries: [checkpoint, companion], engine: "diffusers" }, {
    second: async () => ({ entries: [checkpoint, native], total_bytes: 11, engine: "sd_cpp" }),
    choose: async ({ offers }) => {
      assert.ok(offers);
      assert.equal(offers.picked, "gguf");
      return { ...await offers.planOf(GGUF, "sd_cpp"), upgrade: false, offer: GGUF, engine: "sd_cpp" };
    },
  });
  await flow.run(repo, gguf);
  assert.equal(flow.plans[1].engine, "sd_cpp");
  assert.deepEqual(flow.staged, [diffusionStagingEntries([checkpoint, native], repo, gguf)]);
  assert.equal(flow.pendingStagedLoad.current?.advanced.engine, "sd_cpp");
  assert.deepEqual(flow.engines, [{ [`${repo}|Q4.gguf`]: "sd_cpp" }]);
  const kept = setup({ entries: [checkpoint, companion], engine: "diffusers" });
  await kept.run(repo, gguf);
  assert.equal(kept.pendingStagedLoad.current?.advanced.engine, "auto");
  assert.deepEqual(kept.engines, []);
});

test("another build taken in the window is picked instead, and its own files are not asked for again", async () => {
  const dense = { ...checkpoint, repo_id: FAST.repoId, gguf_filename: null, files: ["transformer/model.safetensors"] };
  const flow = setup({ entries: [checkpoint, companion] }, {
    second: async () => ({ entries: [dense], total_bytes: 10 }),
    choose: async ({ offers }) => ({ ...await offers!.planOf(FAST), upgrade: false, offer: FAST }),
  });
  assert.equal(await flow.run(repo, gguf), true);
  assert.deepEqual(flow.taken, [FAST]);
  assert.deepEqual([flow.staged.length, flow.loads.length, flow.pendingStagedLoad.current], [0, 0, null]);
  const agreed = flow.agreedOffer.current;
  assert.ok(agreed);
  const next = setup({ entries: [dense] }, { agreed });
  await next.run(FAST.repoId, { kind: "pipeline" });
  assert.deepEqual([next.prompts.length, next.staged.length, next.agreedOffer.current], [0, 1, null]);
  // Other files than those agreed to are asked for.
  const other = setup({ entries: [dense, companion] }, { agreed });
  await other.run(FAST.repoId, { kind: "pipeline" });
  assert.equal(other.prompts.length, 1);
});

test("a load that bakes LoRAs in offers no other build, which would load without them", async () => {
  const loras = [{ id: "trained", weight: 1 }];
  const flow = setup({ entries: [checkpoint, companion] });
  await flow.run(repo, { kind: "pipeline" }, "hub", undefined, false, undefined, true, { loras });
  assert.equal(flow.prompts[0].offers, null);
  assert.deepEqual(flow.pendingStagedLoad.current?.advanced.loras, loras);
  const plain = setup({ entries: [checkpoint, companion] });
  await plain.run(repo, { kind: "pipeline" });
  assert.ok(plain.prompts[0].offers);
});

test("a model that is here and lacks only its helpers has no other build to choose", async () => {
  const flow = setup({ entries: [companion] });
  await flow.run(repo, gguf);
  assert.equal(flow.prompts[0].offers, null);
});

test("cancelling a cached or new model's companion download starts neither a job nor a load", async () => {
  for (const entries of [[companion], [checkpoint, companion]]) {
    const flow = setup({ entries }, { choose: async () => null });
    assert.equal(await flow.run(repo, gguf), false);
    assert.equal(flow.prompts.length, 1);
    assert.equal(flow.staged.length, 0);
    assert.equal(flow.loads.length, 0);
    assert.equal(flow.pendingStagedLoad.current, null);
    assert.deepEqual(flow.errors, []);
    assert.deepEqual(flow.notifications, ["prepare", "dismiss", "prompt"]);
  }
});

test("a later pick retires an unanswered prompt even if the old dialog returns acceptance", async () => {
  let finish!: (choice: ImageDownloadChoice) => void;
  const flow = setup({ entries: [companion] }, {
    choose: (asked) =>
      asked.model === repo
        ? new Promise((resolve) => { finish = resolve; })
        : Promise.resolve({ ...asked, upgrade: false }),
  });
  const old = flow.run(repo, gguf, "hub", flow.pickGuard.claim());
  await new Promise((resolve) => setImmediate(resolve));
  const request = flow.prompts[0];
  assert.equal(request.signal?.aborted, false);
  await flow.run("other/repo", gguf, "hub", flow.pickGuard.claim());
  assert.equal(request.signal?.aborted, true);
  const notifications = [...flow.notifications];
  finish({ ...request, upgrade: false });
  await old;
  assert.deepEqual(flow.notifications, notifications);
  assert.equal(flow.staged.length, 1);
  assert.deepEqual(flow.prompts.map((p) => p.model), [repo, "other/repo"]);
});

test("explicit encoder or native picks keep their settings and never offer an upgrade", async () => {
  for (const advanced of [{ text_encoder_quant: "fp8" }, { text_encoder_file: ["mine"] }, { engine: "sd_cpp" }] as const) {
    const flow = setup({ ...cached, entries: [companion] }, { advanced: { ...advanced } as Settings });
    await flow.run(repo, gguf);
    assert.equal(flow.prompts.length, 1);
    assert.equal(flow.prompts[0].getUpgrade, undefined);
    assert.equal(flow.pendingStagedLoad.current?.advanced.require_cached_text_encoder, undefined);
    assert.deepEqual(flow.pendingStagedLoad.current?.advanced, { ...flow.plans[0], local_files_only: true, download_dir: "" });
  }
});

test("Download only keeps its single step, since it was picked to download", async () => {
  const flow = setup({ entries: [companion] }, { downloadOnly: true });
  await flow.run(repo, gguf);
  assert.equal(flow.prompts.length, 0);
  assert.equal(flow.staged.length, 1);
  assert.equal(flow.loads.length, 0);
});

test("Download only fetches the build whose size the picker shows", async () => {
  const native = { ...companion, repo_id: "unsloth/Qwen3-VL-8B-Instruct-GGUF", files: ["encoder.gguf"], bytes: 1 };
  const second = async () => ({ entries: [checkpoint, native], required_bytes: 11, total_bytes: 11, engine: "sd_cpp" as const });
  const large = { entries: [checkpoint, companion], required_bytes: 23, engine: "diffusers" as const };
  const bytes = async (options: Parameters<typeof setup>[1], plan = large) => {
    const flow = setup(plan, { downloadOnly: true, second, ...options });
    await flow.run(repo, gguf);
    assert.deepEqual([flow.prompts.length, flow.loads.length, flow.engines.length], [0, 0, 0]);
    return flow.staged[0].map((entry) => entry.repoId);
  };
  assert.deepEqual(await bytes({ weighs: true }), [repo, native.repo_id]);
  assert.deepEqual(await bytes({ weighs: false }), [repo, companion.repo_id], "an engine was chosen, or this card weighs none");
  assert.deepEqual(await bytes({ weighs: true }, { ...large, required_bytes: 14 }), [repo, companion.repo_id]);
});

test("a model that needs no companion files still asks before it downloads", async () => {
  const refused = setup({ entries: [checkpoint] }, { choose: async () => null });
  assert.equal(await refused.run(repo, gguf), false);
  assert.deepEqual(refused.prompts[0].entries.map((e) => e.bytes), [checkpoint.bytes]);
  assert.equal(refused.staged.length, 0);
  const accepted = setup({ entries: [checkpoint] });
  await accepted.run(repo, gguf);
  assert.equal(accepted.staged.length, 1);
});

test("local GGUFs can require companions, while local pipelines load directly", async () => {
  const flow = setup({ entries: [companion] }, { choose: async () => null });
  assert.equal(await flow.run("/models", gguf, "local"), false);
  await flow.run("/models", { kind: "pipeline" }, "local");
  assert.equal(flow.prompts.length, 1);
  assert.equal(flow.loads.length, 1);
  assert.equal(flow.plans.length, 1);
});

test("an incomplete online plan or failed dialog never starts an unapproved Qwen transfer", async () => {
  for (const flow of [
    setup({ plan_failed: true, entries: [companion] }),
    setup({ entries: [companion] }, { choose: async () => { throw new Error("dismissed"); } }),
  ]) {
    assert.equal(await flow.run(repo, gguf), false);
    assert.equal(flow.errors.length, 1);
    assert.equal(flow.staged.length, 0);
    assert.equal(flow.loads.length, 0);
  }
});

test("empty, incomplete or unavailable plans may only try cached files, including local GGUFs", async () => {
  for (const source of ["hub", "local"]) {
    for (const flow of [setup({}), setup({ plan_failed: true }), setup({}, { planError: true })]) {
      assert.equal(await flow.run(source === "hub" ? repo : "/models", gguf, source), true);
      assert.equal(flow.loads.length, 1);
      assert.equal(flow.loads[0].local_files_only, true);
      assert.equal(flow.prompts.length, 0);
      assert.equal(flow.staged.length, 0);
    }
  }
});

test("a refused Download only plan passes its error on, so a refused LoRA selection can be cleared", async () => {
  const refused = setup({}, { downloadOnly: true, planError: true });
  assert.equal(await refused.run(repo, gguf), true);
  assert.deepEqual(refused.refusals.map((error) => (error as Error).message), ["Hub unavailable"]);
  assert.equal(refused.errors.length, 1);
  assert.equal(refused.loads.length, 0);
  // A load that falls back to cached files keeps the selection: the load itself decides.
  const cachedLoad = setup({}, { planError: true });
  await cachedLoad.run(repo, gguf);
  assert.deepEqual(cachedLoad.refusals, []);
});

test("a pinned local pipeline never offers the logical Hub encoder", async () => {
  const flow = setup({ ...cached, entries: [checkpoint] });
  await flow.run("/cache/snapshot", { kind: "pipeline", displayRepoId: repo });
  assert.equal(flow.prompts.length, 0);
  assert.equal(flow.staged.length, 0);
  assert.equal(flow.loads[0].local_files_only, true);
  assert.equal(flow.loads[0].require_cached_text_encoder, undefined);
});

test("leaving Images during an INT8 lookup prevents the late result from staging or loading", async () => {
  let finish!: () => void;
  const flow = setup(cached, {
    upgradeReady: new Promise<void>((resolve) => { finish = resolve; }),
    choose: async (request) => ({ ...await request.getUpgrade!(), upgrade: true }),
  });
  const pending = flow.run(repo, gguf, "hub", flow.pickGuard.claim());
  await new Promise((resolve) => setImmediate(resolve));
  flow.pickGuard.release();
  flow.consent.current?.abort();
  assert.equal(flow.prompts[0].signal?.aborted, true);
  finish();
  await pending;
  assert.equal(flow.plans[1].text_encoder_quant, "int8");
  assert.equal(flow.staged.length, 0);
  assert.equal(flow.loads.length, 0);
  assert.equal(flow.pendingStagedLoad.current, null);
});

test("an Auto LoRA reload replans dense weights before a cache-only load", async () => {
  const body = callbackBody("handleLoad");
  const advanced = { loras: [{ id: "style", weight: 0.5 }] };
  const dense = { ...checkpoint, gguf_filename: null, files: ["transformer/model.safetensors"] };
  for (const accept of [false, true]) {
    const flow = setup({ entries: [dense] }, {
      choose: async (request) => accept ? { ...request, upgrade: false } : null,
    });
    const pending = { current: { load: "next" } };
    const load = new Function(
      "pendingRecalledGeneration", "replanReloadRef", "status", "setExternalModelId", body,
    )(
      pending,
      { current: (id: string, opts: unknown, snapshot: Settings) =>
        flow.run(id, opts, "hub", undefined, true, undefined, true, snapshot) },
      { resolved: { transformer_quant: { source: "auto" } } },
      () => assert.fail("reload bypassed the download plan"),
    );
    assert.equal(await load("org/model", { kind: "pipeline" }, advanced, undefined, true), accept);
    assert.deepEqual(flow.plans[0].loras, advanced.loras);
    assert.equal(flow.prompts.length, 1);
    assert.equal(flow.staged.length, accept ? 1 : 0);
    assert.equal(flow.loads.length, 0);
    if (accept) {
      assert.equal(flow.pendingStagedLoad.current?.advanced.local_files_only, true);
      assert.deepEqual(flow.staged[0][0].files, dense.files);
    } else {
      assert.equal(pending.current, null);
    }
  }
});

test("an Auto reload that overrides encoder or VAE files replans before a cache-only load", async () => {
  const body = callbackBody("handleLoad");
  for (const advanced of [{ text_encoder_file: ["te/model.safetensors"] }, { vae_file: "vae.safetensors" }]) {
    const replanned: unknown[] = [];
    const load = new Function(
      "pendingRecalledGeneration", "replanReloadRef", "status", "setExternalModelId", body,
    )(
      { current: null },
      { current: async (_id: string, _opts: unknown, snapshot: unknown) => (replanned.push(snapshot), true) },
      { resolved: { transformer_quant: { source: "auto" } } },
      () => assert.fail("reload bypassed the download plan"),
    );
    assert.equal(await load("org/model", { kind: "pipeline" }, advanced, undefined, true), true);
    assert.deepEqual(replanned, [advanced]);
  }
});

test("a local pipeline plans new adapters against the local path", async () => {
  const adapter = { ...companion, repo_id: "org/style", files: ["style.safetensors"] };
  const opts = { kind: "pipeline", displayRepoId: "org/model" };
  const snapshot = { loras: [{ id: adapter.repo_id, weight: 1 }] };
  const flow = setup({ entries: [adapter] });
  await flow.run("/cache/model", opts, "local", undefined, true, undefined, true, snapshot);
  assert.deepEqual(flow.targets, ["/cache/model"]);
  assert.deepEqual(flow.plans[0].loras, snapshot.loras);
  assert.equal(flow.prompts.length, 1);
  assert.equal(flow.loads.length, 0);
  assert.equal(flow.staged[0][0].repoId, "org/style");
});

test("a remembered model or LoRA reload preserves its precision and files through consent", async () => {
  const body = callbackBody("handleLoad");
  const advanced = {
    text_encoder_quant: "int8",
    loras: [{ id: "style", weight: 0.5 }],
    family_override: "qwen-image-2.1",
    vae_file: "vae.safetensors",
  };
  for (const accept of [false, true]) {
    const flow = setup({ entries: [encoder] }, {
      choose: async (request) => accept ? { ...request, upgrade: false } : null,
    });
    const pending = { current: { load: 2 } };
    const load = new Function("pendingRecalledGeneration", "replanReloadRef", body)(
      pending, { current: (id: string, opts: unknown, snapshot: Settings) =>
        flow.run(id, opts, "hub", undefined, true, undefined, true, snapshot) },
    );
    assert.equal(await load(repo, gguf, advanced, undefined, true), accept);
    assert.equal(flow.prompts.length, 1);
    assert.equal(flow.prompts[0].getUpgrade, undefined);
    assert.equal(flow.staged.length, accept ? 1 : 0);
    assert.equal(flow.loads.length, 0);
    assert.deepEqual(flow.plans[0], { ...advanced, engine: "auto" });
    if (accept) {
      assert.deepEqual(flow.pendingStagedLoad.current?.advanced, {
        ...advanced, engine: "auto", local_files_only: true, download_dir: "",
      });
    } else {
      assert.equal(pending.current, null);
    }
  }
});

function reloadFlow(answer: (request: Settings) => Promise<unknown>, accept: boolean) {
  const flow = setup({ entries: [{ ...checkpoint, gguf_filename: null, files: ["transformer/model.safetensors"] }] }, {
    choose: async (request) => accept ? { ...request, upgrade: false } : null,
  });
  const requests: Settings[] = [];
  const failures: unknown[] = [];
  const controls: Record<string, unknown> = {};
  const set = (name: string) => (value: unknown) => { controls[name] = value; };
  const noOp = () => {};
  const last = { repoId: "org/model" };
  const lastLoad = { current: last };
  const scope = {
    pendingRecalledGeneration: { current: null },
    replanReloadRef: { current: (id: string, opts: unknown, snapshot: Settings) =>
      flow.run(id, opts, "hub", undefined, true, undefined, true, snapshot) },
    status: { loaded: true, resolved: {
      speed_mode: { requested: null, value: "deferred", source: "auto" },
      transformer_cache: { requested: "static", value: "static", source: "explicit" },
      cpu_offload: { requested: null, value: false, source: "auto" },
    } },
    setExternalModelId: noOp, cloudBeforePick: { current: null }, pollTimer: { current: null }, cancelSeq: { current: 0 }, loadSeq: { current: 0 },
    pickSeq: { current: 0 }, pendingStart: { current: null }, dismissLoadAnyway: noOp, dismissLoadToast: noOp,
    setBusy: set("busy"), lastLoadSig: { current: null }, lastLoad, lastLoadRevert: { current: null }, lastLoadAttempt: { current: null },
    loadToast: { open: noOp, update: noOp }, pickToast: { take: noOp }, IDLE_PROGRESS: {}, SAVING_PROGRESS: {},
    currentLoadAdvanced: () => assert.fail("a reload keeps its own settings"), nativeLoadAdvanced: (picked: Settings) => picked,
    engineFor: () => undefined, engineSelection: { current: {} }, sendsEngine: () => false, sendsTransformerQuant: () => true,
    bakedLorasOnLoad: { current: false }, componentFileFields: () => ({}), rememberPendingImageLoad: noOp, clearPendingImageLoad: noOp,
    setCanReapply: noOp, readAllowOversizedLoad: () => false, retryWhileCurrent: noOp, watchSavingPhase: () => ({ stop: noOp }),
    getDiffusionLoadProgress: noOp, hfApiToken: noOp, getHfToken: noOp, pendingEvicted: { current: [] }, evictedSlotsFrom: () => [], resyncEvicted: noOp,
    loadDiffusionModel: (request: Settings) => (requests.push(request), answer(request)),
    pollLoadProgress: noOp, setEngineSeed: noOp, dropRefusedLoras: noOp, offerLoadAnywayFor: () => false,
    reportLoadFailure: (error: unknown) => failures.push(error), refreshStatus: async () => {}, setFailedLoadReseed: () => { controls.reseeded = true; },
    setSpeedMode: set("speed"), setTransformerCache: set("cache"), setCpuOffload: set("offload"),
    isFilesNotHereRefusal, isLoadCancelled, loadedSpeedControls,
  };
  const load = new Function(...Object.keys(scope), callbackBody("handleLoad"))(...Object.values(scope));
  return { flow, load, requests, failures, controls, kept: () => lastLoad.current === last };
}

const filesNotHere = async () => {
  throw await loadRequestError(new Response(JSON.stringify({ detail: "org/model needs 7.8 GB of files" }), {
    status: 409, headers: { "x-unsloth-refusal": "files-not-here" },
  }));
};

test("a reload whose files are not here asks for them, and Cancel shows the loaded model's settings again", async () => {
  const cancelled = reloadFlow(filesNotHere, false);
  assert.equal(await cancelled.load("org/model", { kind: "pipeline" }, { speed_mode: "off", cpu_offload: true }, undefined, true), false);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(cancelled.requests.length, 1);
  assert.equal(cancelled.requests[0].local_files_only, true);
  assert.equal(cancelled.flow.prompts.length, 1);
  assert.equal(cancelled.flow.staged.length, 0);
  assert.equal(cancelled.flow.loads.length, 0);
  assert.deepEqual(cancelled.failures, []);
  assert.equal(cancelled.kept(), true);
  assert.deepEqual(cancelled.controls, { busy: null, speed: "auto", cache: "static", offload: false, reseeded: true });

  const accepted = reloadFlow(filesNotHere, true);
  assert.equal(await accepted.load("org/model", { kind: "pipeline" }, { speed_mode: "off" }, undefined, true), true);
  assert.equal(accepted.requests.length, 1);
  assert.equal(accepted.flow.staged.length, 1);
  assert.equal(accepted.flow.plans[0].speed_mode, "off");
  assert.equal(accepted.flow.plans[0].local_files_only, undefined);
  assert.equal(accepted.flow.pendingStagedLoad.current?.advanced.speed_mode, "off");
  assert.deepEqual(accepted.controls, { busy: null });
});

test("Reapply with a named precision plans the files for the Speed it is sent with, before any load", async () => {
  const settings = { transformer_quant: "int8", speed_mode: "off" };
  const cancelled = reloadFlow(filesNotHere, false);
  assert.equal(await cancelled.load("org/model-GGUF", { kind: "gguf" }, settings, undefined, true), false);
  const { flow } = cancelled;
  assert.deepEqual([flow.plans[0].transformer_quant, flow.plans[0].speed_mode], ["int8", "off"]);
  assert.deepEqual([flow.prompts.length, flow.staged.length, flow.loads.length, cancelled.requests.length], [1, 0, 0, 0]);
});

test("only a reload refused for its files asks: other loads and other refusals show their error", async () => {
  const first = reloadFlow(filesNotHere, true);
  assert.equal(await first.load("org/model", { kind: "pipeline" }, { speed_mode: "off", local_files_only: true }), false);
  const other = reloadFlow(async () => { throw new Error("no"); }, true);
  assert.equal(await other.load("org/model", { kind: "pipeline" }, { speed_mode: "off" }, undefined, true), false);
  for (const flow of [first, other]) {
    assert.equal(flow.flow.prompts.length, 0);
    assert.equal(flow.failures.length, 1);
    assert.equal("speed" in flow.controls, false);
  }
});

test("a load that did not start is no pending change once the loaded model's settings are back", () => {
  assert.match(source, /build: `[^`]*\$\{resolvedKey\}\|\$\{failedLoadReseed\}`/);
});

test("Load anyway after a refused reload is still a reload, so it asks for missing files too", () => {
  assert.match(source, /retryLoadRef\.current\?\.\(repoId, opts, \{ \.\.\.picked, allow_oversized_load: true \}, undefined, reload\)/);
});

test("Auto carries a planned BF16 encoder through both staged and already cached loads", async () => {
  const dense = { ...companion, files: ["text_encoder/model.safetensors"] };
  for (const entries of [[], [dense], [{ ...dense, checkpoint: true }]]) {
    const flow = setup({ planned_te_bf16_auto: true, entries });
    await flow.run("unsloth/Qwen-Image-2.1", { kind: "pipeline" });
    const settings = flow.pendingStagedLoad.current?.advanced ?? flow.loads[0];
    assert.equal(settings.local_files_only, true);
    assert.equal(settings.planned_te_bf16_auto, true);
    assert.equal(settings.text_encoder_quant, undefined);
  }
});

test("another build taken in the window loads with the precisions it was planned with", () => {
  for (const file of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
    const body = readSrc(file).match(/takeOfferRef\.current = \(offer\) => \{([\s\S]*?)\n    \};/)![1];
    const shownFor = (kind: string, transformerQuant: string, textEncoderQuant: string, precision?: string) => {
      const shown: object[] = [];
      new Function("offer", "precisionFor", "showPrecisionOf", "handleModelSelect", "offerPickMeta", body)(
        { kind, repoId: "org/m", loadKind: "pipeline", precision },
        () => ({ transformerQuant, textEncoderQuant }),
        (_of: object, now: object) => shown.push(now),
        () => undefined,
        () => undefined,
      );
      return shown;
    };
    assert.deepEqual(shownFor("full", "none", "int8", "none"), [{ transformerQuant: "none", textEncoderQuant: "none" }]);
    assert.deepEqual(shownFor("fast_fp8", "auto", "none"), [{ transformerQuant: "auto", textEncoderQuant: "auto" }]);
    assert.deepEqual(shownFor("full", "none", "none", "none"), []);
    assert.deepEqual(shownFor("full", "auto", "auto"), []);
  }
});

test("the files and the load after them go to the folder the plan names", async () => {
  for (const entries of [[{ ...companion, download_dir: "/mnt/usb" }], []]) {
    const flow = setup({ ...cached, entries, download_dir: "/mnt/usb" });
    await flow.run(repo, gguf);
    const [advanced] = entries.length ? [flow.pendingStagedLoad.current?.advanced] : flow.loads;
    assert.equal(advanced?.download_dir, "/mnt/usb");
    assert.deepEqual(flow.staged.flat().map((entry) => entry.downloadDir), entries.map(() => "/mnt/usb"));
  }
});

test("selecting a native-only redraw tool routes an Auto GGUF load to sd_cpp without overriding explicit picks", async () => {
  const nativeOnly = { [repo]: ["img2img", "upscale", "inpaint", "outpaint"] };
  const auto = setup(
    { entries: [], total_bytes: 0 },
    { engineFor: () => undefined, workflow: "inpaint", nativeOnly },
  );
  await auto.run(repo, gguf);
  assert.equal(auto.plans[0]?.engine, "sd_cpp");
  assert.equal(auto.loads[0]?.engine, "sd_cpp");

  const explicit = setup(
    { entries: [], total_bytes: 0 },
    { engineFor: () => "diffusers", workflow: "inpaint", nativeOnly },
  );
  await explicit.run(repo, gguf);
  assert.equal(explicit.plans[0]?.engine, "diffusers");
  assert.equal(explicit.loads[0]?.engine, "diffusers");

  const create = setup(
    { entries: [], total_bytes: 0 },
    { engineFor: () => undefined, workflow: "create", nativeOnly },
  );
  await create.run(repo, gguf);
  assert.equal(create.plans[0]?.engine, "auto");
  assert.equal(create.loads[0]?.engine, "auto");

  const forced = setup(
    { entries: [], total_bytes: 0 },
    { engineFor: () => undefined, forced: "diffusers", workflow: "inpaint", nativeOnly },
  );
  await forced.run(repo, gguf);
  assert.equal(forced.plans[0]?.engine, "auto");
  assert.equal(forced.loads[0]?.engine, "auto");

  const upper = setup(
    { entries: [], total_bytes: 0 },
    { engineFor: () => undefined, workflow: "inpaint", nativeOnly: { [repo.toUpperCase()]: nativeOnly[repo] } },
  );
  await upper.run(repo, gguf);
  assert.equal(upper.plans[0]?.engine, "sd_cpp");
  assert.equal(upper.loads[0]?.engine, "sd_cpp");

  const offered = setup(
    { entries: [checkpoint], total_bytes: checkpoint.bytes },
    {
      engineFor: () => undefined,
      workflow: "inpaint",
      nativeOnly: { [GGUF.repoId]: nativeOnly[repo] },
      choose: async (request) => {
        await request.offers?.planOf(GGUF);
        return null;
      },
    },
  );
  await offered.run(FAST.repoId, { kind: "pipeline" });
  assert.equal(offered.plans[1]?.engine, "sd_cpp");
});
