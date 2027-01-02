// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as PresetApi from "../src/features/generation-presets/api.ts";
import type { useMediaGenerationPresets } from "../src/features/generation-presets/use-media-generation-presets.ts";
import { open, react } from "./helpers/component-view.ts";
import { readText } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const IMAGES = readText("../src/features/images/images-page.tsx");
const VIDEO = readText("../src/features/video/video-page.tsx");
const HOOK = readText(
  "../src/features/generation-presets/use-media-generation-presets.ts",
);

function dropResidentState(source: string) {
  const start = source.indexOf("const dropResidentState = useCallback(");
  assert.ok(start > 0, "dropResidentState must exist");
  return source.slice(start, source.indexOf("]);", start));
}

for (const [page, source] of [
  ["images", IMAGES],
  ["video", VIDEO],
] as const) {
  test(`${page}: cancelling or ejecting a load hands the pick back`, () => {
    const body = dropResidentState(source);
    assert.match(body, /revertPick\(quantRevert\.current\);/);
    assert.match(body, /quantRevert\.current = null;/);
  });

  test(`${page}: every pick baselines supersession on itself`, () => {
    // A second pick reuses the rollback object, so read the counter outside the claim.
    const apply = source.slice(
      source.indexOf("ModelDefaults = useCallback("),
      source.indexOf("const recommended = defaultsFor(repoId);"),
    );
    assert.match(apply, /const claimedAt = \w+FormClaimId\(\);/);
    assert.match(
      apply,
      /pickRecipeSuperseded\.current = \(\) => \w+FormClaimId\(\) !== claimedAt;/,
    );
    const claimBlock = apply.slice(
      apply.indexOf("if (revert && !revert.releaseRecipeClaim) {"),
      apply.indexOf("const claimedAt"),
    );
    assert.doesNotMatch(claimBlock, /claimedAt/, "the baseline must survive a reused rollback");
  });

  test(`${page}: a superseded pick does not roll the recipe back`, () => {
    const revert = source.slice(
      source.indexOf("const revertPick = useCallback("),
      source.indexOf("r.releaseRecipeClaim?.();"),
    );
    const guard = revert.indexOf("if (!pickRecipeSuperseded.current?.()) {");
    assert.ok(guard > 0, "the value restore must sit behind the supersession guard");
    assert.ok(guard < revert.indexOf("cur === r.appliedSteps"));
    assert.ok(guard < revert.indexOf("cur === r.appliedGuidance"));
  });

  test(`${page}: a preset's negative prompt is revealed, not applied behind a closed field`, () => {
    const apply = source.slice(source.indexOf("PresetParams = useCallback("));
    const setter = apply.search(/setNegative(Prompt\(params\.negativePrompt|Choice\(negativeFromStored\(params\))\);/);
    assert.ok(setter > 0);
    assert.match(
      apply.slice(setter, setter + 400),
      /if \(params\.negativePrompt\) setNegativeOpen\(true\);/,
    );
  });
}

test("closing Images at download consent keeps the recipe of the model Generate recalls", () => {
  assert.match(IMAGES, /const planningPick = pickInFlight && busy !== "loading";/);
  assert.match(IMAGES, /planningPick && !pickRecipeSuperseded\.current\?\.\(\)/);
  assert.match(IMAGES, /useMediaGenerationPresets\(\{\s*deferRecipeSave,/);
  assert.match(VIDEO, /useMediaGenerationPresets\(\{\s*deferRecipeSave,/);
  const video = VIDEO.match(/const deferRecipeSave = useCallback\(\s*(\(\) => [^\n]*),\s*\[busy, pickOnTrial\]/)?.[1];
  assert.ok(video);
  const deferred = (pickOnTrial: boolean, busy: string | null, superseded: boolean) =>
    new Function("pickOnTrial", "busy", "pickRecipeSuperseded", `return (${video})()`)(
      pickOnTrial, busy, { current: () => superseded },
    );
  assert.equal(deferred(true, null, false), true);
  assert.equal(deferred(true, "loading", false), false, "a started load saves its settings");
  assert.equal(deferred(true, null, true), false, "a preset chosen after the pick is the user's own");
  assert.equal(deferred(false, null, false), false);
  // Both the 400 ms timer and the beforeunload flush write currentParams.
  assert.match(HOOK, /if \(!deferRecipeSave\?\.\(\)\) latestSettingsRef\.current = settings;/);
  assert.match(HOOK, /if \(!presetsReady \|\| deferRecipeSave\?\.\(\)\) \{\s*return;\s*\}\s*const timer/);
  assert.match(HOOK, /\[deferRecipeSave, kind, presetsReady, queueWrite, settings\]/);
});

test("the form claim counter is readable, so a pick can tell it was superseded", () => {
  assert.match(HOOK, /const formClaimId = useCallback\(\(\) => formClaim\.current, \[\]\);/);
  assert.match(HOOK, /^\s+formClaimId,$/m, "and returned from the hook");
});

test("a preset write that failed gives its form claim back", () => {
  for (const name of ["const savePreset = useCallback(", "const deletePreset = useCallback("]) {
    const body = HOOK.slice(HOOK.indexOf(name));
    const failure = body.slice(body.indexOf("} catch (error) {"));
    assert.match(
      failure.slice(0, failure.indexOf("toast.error")),
      /if \(formClaim\.current === claim\) formClaim\.current = previousClaim;/,
      `${name} must restore the claim before reporting the failure`,
    );
  }
});

test("state writes go out one at a time, newest last", () => {
  // Concurrent PUTs land in any order and the store keeps the last.
  assert.match(
    HOOK,
    /inflightWriteRef\.current = inflightWriteRef\.current\s*\n?\s*\.catch\(\(\) => undefined\)\s*\n?\s*\.then\(write\);/,
  );
  for (const [recipe, site] of [
    ["settings", "saveMediaGenerationPresetSettings(kind, settings)"],
    ["latest", "saveMediaGenerationPresetSettings(kind, latest, true)"],
  ]) {
    const at = HOOK.indexOf(site);
    assert.ok(at > 0, site);
    assert.match(
      HOOK.slice(at - 120, at),
      new RegExp(`queueWrite\\(${recipe}, \\(\\) =>\\s*$`),
      `${site} must go through the queue`,
    );
  }
});

test("a delete clears the selection even when a pick took the form meanwhile", () => {
  const del = HOOK.slice(
    HOOK.indexOf("const deletePreset = useCallback("),
    HOOK.indexOf("const activeDefinition ="),
  );
  assert.match(
    del,
    /restoreDefaultAfterDelete\(paramsBeforeDelete, formClaim\.current === claim\);/,
  );
  const restore = HOOK.slice(
    HOOK.indexOf("const restoreDefaultAfterDelete = useCallback("),
    HOOK.indexOf("const deletePreset = useCallback("),
  );
  assert.match(restore, /ownsForm &&/);
  assert.match(restore, /setActivePreset\(DEFAULT_PRESET_NAME\);/);
});

test("a store with presets but no recipe still hydrates the library", () => {
  // saved:false means recipe defaults; named presets may still exist.
  assert.match(
    HOOK,
    /hydrateLocalSettings\("fresh", settings\.customPresets \?\? \[\]\)/,
  );
  const hydrate = HOOK.slice(HOOK.indexOf("const hydrateLocalSettings = useCallback("));
  assert.match(hydrate.slice(0, hydrate.indexOf("setActivePreset")), /setCustomPresets\(custom\);/);
});

test("video defers both status seeds to a preset picked during the load", () => {
  // Duration and steps/guidance seed separately, so both must ask.
  const asks = VIDEO.match(/pickRecipeSuperseded\.current\?\.\(\) \?\? false,/g) ?? [];
  assert.equal(asks.length, 2);
  const seed = VIDEO.slice(VIDEO.indexOf("const applyDefaults = shouldApplyModelDefaults("));
  assert.ok(
    seed.indexOf("pickRecipeSuperseded.current = null;") <
      seed.indexOf("modelSeeded.current = true;"),
    "the confirmed pick's question is answered once, in the later of the two effects",
  );
});

test("a preset copy is never resent on a network error, and a named save still is", async () => {
  const calls: unknown[] = [];
  const { upsertMediaGenerationPreset } = loadWithStubs<typeof PresetApi>(
    new URL("../src/features/generation-presets/api.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (url: string, _init: RequestInit, options?: { retryNetworkErrors?: boolean }) => {
          calls.push([url, options?.retryNetworkErrors ?? true]);
          return Response.json({ saved: true });
        },
      },
    },
  );
  const preset = { name: "Default 1", params: {} };
  await upsertMediaGenerationPreset("image", preset, true);
  await upsertMediaGenerationPreset("image", preset);
  await upsertMediaGenerationPreset("image", preset, false, true);
  const url = "/api/settings/generation-presets/image/custom";
  assert.deepEqual(calls, [
    [`${url}?copy=true`, false],
    [url, true],
    [`${url}?create_only=true`, true],
  ]);
});

type Recipe = { width: number; steps: number };
type Row = { activePreset: string; currentParams: Recipe };

const SAVE_AFTER_MS = 30;
const sleep = (ms: number) => new Promise((done) => setTimeout(done, ms));

type Preset = { name: string; params: Recipe };

function formOn(server: { row: Row; puts: Row[]; refuse?: boolean; loseAnswer?: boolean; presets?: Preset[]; taken?: string }, kind: "image" | "video" | "training") {
  const leaving = new Set<() => void>();
  const saveFlags: [boolean, boolean][] = [];
  let savePreset!: (name: string) => Promise<string | null>;
  let listed: string[] = [];
  let selectPreset!: (name: string) => void;
  const picked: (boolean | undefined)[] = [];
  class PresetWriteRefused extends Error {}
  const window = {
    setTimeout: (run: () => void) => setTimeout(run, SAVE_AFTER_MS),
    clearTimeout,
    addEventListener: (_: string, run: () => void) => leaving.add(run),
    removeEventListener: (_: string, run: () => void) => leaving.delete(run),
  };
  const { useMediaGenerationPresets: useForm } = loadWithStubs<{ useMediaGenerationPresets: typeof useMediaGenerationPresets }>(
    new URL("../src/features/generation-presets/use-media-generation-presets.ts", import.meta.url),
    {
      react,
      "@/lib/toast": { toast: { error: () => undefined } },
      "./api": {
        PresetWriteRefused,
        getMediaGenerationPresetSettings: async () => ({ saved: true, customPresets: server.presets ?? [], ...server.row }),
        upsertMediaGenerationPreset: async (_kind: string, preset: Preset, copy = false, createOnly = false) => {
          saveFlags.push([copy, createOnly]);
          if (createOnly && preset.name === server.taken) throw new PresetWriteRefused("taken");
          return { saved: true };
        },
        saveMediaGenerationPresetSettings: async (_kind: string, row: Row) => {
          server.puts.push(row);
          if (server.refuse) throw new Error("no answer");
          server.row = structuredClone(row);
          if (server.loseAnswer) throw new Error("answer lost");
          return { saved: true };
        },
      },
    },
    { relativePassthrough: true },
  );
  const defaults = { width: 1024, steps: 8 };
  let params: Recipe = { ...defaults };
  const applyParams = (next: Recipe, named?: boolean) => {
    picked.push(named);
    return (params = { ...next });
  };
  const page = open(() => {
    const form = useForm({ kind, defaultParams: defaults, currentParams: params, applyParams });
    savePreset = form.savePreset;
    selectPreset = form.selectPreset;
    listed = form.presets.map((preset) => preset.name);
    return null;
  });
  const draw = async () => {
    Object.assign(globalThis, { window });
    await page.settle();
  };
  const settle = async () => {
    await draw();
    await sleep(3 * SAVE_AFTER_MS);
  };
  const close = async () => {
    for (const run of leaving) run();
    await sleep(1);
  };
  return {
    settle,
    close,
    saveFlags,
    save: (name: string) => savePreset(name),
    listed: () => listed,
    select: (name: string) => selectPreset(name),
    picked,
    change: async (next: Partial<Recipe>) => {
      params = { ...params, ...next };
      await settle();
    },
    changeAndClose: async (next: Partial<Recipe>) => {
      params = { ...params, ...next };
      await draw();
      await close();
    },
  };
}

for (const kind of ["image", "video", "training"] as const) {
  test(`${kind}: closing an untouched window leaves what another window stored since`, async () => {
    const server = { row: { activePreset: "Default", currentParams: { width: 512, steps: 8 } }, puts: [] as Row[] };
    const idle = formOn(server, kind);
    await idle.settle();
    const used = formOn(server, kind);
    await used.settle();
    await used.change({ width: 768, steps: 20 });
    await used.close();
    const written = server.puts.length;
    await idle.close();
    assert.equal(server.puts.length, written, "the untouched form is not sent again");
    assert.deepEqual(server.row.currentParams, { width: 768, steps: 20 });

    const again = formOn(server, kind);
    await again.settle();
    await again.changeAndClose({ steps: 30 });
    assert.deepEqual(server.row.currentParams, { width: 768, steps: 30 }, "a last change is still stored on closing");
  });
}

test("only a new name uses create-only; Update and Save copy keep their own behavior", async () => {
  const form = formOn({ row: { activePreset: "Default", currentParams: { width: 512, steps: 8 } }, puts: [] }, "image");
  await form.settle();
  await form.save(" Cover ");
  await form.change({ width: 768 });
  await form.save("Cover");
  await form.settle();
  await form.save("Default");
  await form.settle();
  await form.close();
  assert.deepEqual(form.saveFlags, [[false, true], [false, false], [true, false]]);
});

test("a refused Save lists the other window's preset, and the next save of that name replaces it", async () => {
  for (const readable of [true, false]) {
    const server = {
      row: { activePreset: "Default", currentParams: { width: 512, steps: 8 } },
      puts: [] as Row[],
      presets: [] as Preset[],
      taken: "Cover",
    };
    const form = formOn(server, "image");
    await form.settle();
    if (readable) server.presets = [{ name: "Cover", params: { width: 640, steps: 4 } }];
    assert.equal(await form.save("Cover"), null);
    await form.settle();
    assert.deepEqual(form.listed(), readable ? ["Default", "Cover"] : ["Default"]);
    assert.equal(await form.save("Cover"), "Cover");
    await form.close();
    assert.deepEqual(form.saveFlags, [[false, true], [false, false]]);
  }
});

test("a form that could not be stored is sent again on closing", async () => {
  const server = { row: { activePreset: "Default", currentParams: { width: 512, steps: 8 } }, puts: [] as Row[], refuse: false };
  const page = formOn(server, "image");
  await page.settle();
  server.refuse = true;
  await page.change({ width: 640 });
  assert.equal(server.row.currentParams.width, 512);
  server.refuse = false;
  await page.close();
  assert.equal(server.row.currentParams.width, 640);
});

test("going back to the last confirmed form is sent when the save between them lost its answer", async () => {
  const server = { row: { activePreset: "Default", currentParams: { width: 512, steps: 8 } }, puts: [] as Row[], loseAnswer: false };
  const page = formOn(server, "image");
  await page.settle();
  server.loseAnswer = true;
  await page.change({ width: 640 });
  assert.equal(server.row.currentParams.width, 640);
  server.loseAnswer = false;
  await page.change({ width: 512 });
  assert.equal(server.row.currentParams.width, 512);
});

test("the page is told whether the user picked a preset of their own, Default or nothing", async () => {
  const server = {
    row: { activePreset: "Default", currentParams: { width: 512, steps: 8 } },
    puts: [] as Row[],
    presets: [{ name: "Wide", params: { width: 1344, steps: 4 } }],
  };
  const form = formOn(server, "image");
  await form.settle();
  for (const name of ["Wide", "Default"]) {
    form.select(name);
    await form.settle();
  }
  await form.close();
  assert.deepEqual(form.picked, [undefined, true, false]);
});
