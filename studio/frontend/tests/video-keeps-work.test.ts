// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { clipLorasNotLoaded } from "../src/features/video/video-lora.ts";
import { runGgufRepoPick } from "../src/lib/diffusion-gguf-pick.ts";
import { readSrc } from "./helpers/kit.ts";
import { effect, handler } from "./helpers/page-code.ts";

const PAGE = "features/video/video-page.tsx";

function hubPick(over: Record<string, unknown>) {
  const done: string[] = [];
  effect(PAGE, "const wanted = routeSearch?.model;", {
    active: true,
    busy: null,
    clipHere: false,
    recoveringVideo: false,
    videoPresets: { hydrated: true },
    routeSearch: { model: "org/new" },
    handledRouteModel: { current: null },
    modelLinkedFromOutside: () => false,
    routedGgufLabel: () => null,
    tellClipHere: () => done.push("told"),
    leaveCloud: () => done.push("left the cloud"),
    loadOrStage: async () => done.push("load"),
    diffusionRoutePick: () => ({ repoId: "org/new", opts: { kind: "pipeline" } }),
    isH3PipelinePick: () => false,
    quantRevert: { current: null },
    ...over,
  })();
  return done;
}

test("a model run from the Hub waits for the clip being made, and takes the page from a cloud model", () => {
  assert.deepEqual(hubPick({ clipHere: true }), ["told"]);
  assert.deepEqual(hubPick({ busy: "loading" }), []);
  assert.deepEqual(hubPick({ recoveringVideo: true }), []);
  assert.deepEqual(hubPick({}), ["left the cloud", "load"]);
});

test("a pick taken back before its load gives the cloud model back", () => {
  for (const started of [false, true]) {
    let generator = "cloud:veo";
    const cloudBeforePick = { current: "" };
    const quantRevert = { current: null as object | null };
    const leave = () =>
      handler<() => void>(PAGE, "leaveCloud", {
        generator,
        cloudBeforePick,
        quantRevert,
        setGenerator: (id: string) => (generator = id),
      })();
    leave();
    quantRevert.current = {};
    leave();
    assert.equal(generator, "");
    if (started) cloudBeforePick.current = "";
    handler<(revert: object) => void>(PAGE, "revertPick", {
      returnToCloud: handler(PAGE, "returnToCloud", {
        cloudBeforePick,
        setGenerator: (id: string) => (generator = id),
      }),
      restoredClip: { current: null },
      pickRecipeSuperseded: { current: () => true },
    })({ prev: null });
    assert.equal(generator, started ? "" : "cloud:veo");
  }
  assert.match(readSrc(PAGE), /setBusy\("loading"\);\s*cloudBeforePick\.current = "";/);
});

test("a cloud model or this computer chosen while a pick waits outlives taking that pick back", () => {
  for (const chosen of ["cloud:sora", ""]) {
    let generator = "";
    const scope = { cloudBeforePick: { current: "cloud:veo" }, setGenerator: (id: string) => (generator = id) };
    handler<(id: string) => void>(PAGE, "chooseRunOn", scope)(chosen);
    handler<() => void>(PAGE, "returnToCloud", scope)();
    assert.equal(generator, chosen);
  }
  // Only the pick itself, its return and the chooser write it.
  assert.equal(readSrc(PAGE).match(/\bsetGenerator\(/g)?.length, 3);
  assert.doesNotMatch(readSrc(PAGE), /=\{setGenerator\}/);
});

test("a deployed adapter runs here, and the text it replaces can come back", () => {
  let left = 0;
  let prompt = "my own words";
  let undo = () => {};
  handler<(args: object) => void>(PAGE, "handleDeployVideoAdapter", {
    busy: null,
    clipHere: false,
    trainedLoraId: () => "style",
    prompt,
    setPrompt: (next: string | ((now: string) => string)) => (prompt = typeof next === "function" ? next(prompt) : next),
    toast: (_: string, { action }: { action: { onClick: () => void } }) => (undo = action.onClick),
    leaveCloud: () => (left += 1),
    quantRevert: { current: null },
    restoredClip: { current: null },
    isH3PipelinePick: () => false,
    loadOrStage: async () => true,
  })({ catalogPath: "/x/style.safetensors", baseRepo: "org/wan", trigger: "in mystyle" });
  assert.deepEqual([left, prompt], [1, "in mystyle"]);
  undo();
  assert.equal(prompt, "my own words");
});

test("Deploy to Video leaves the picture or clip of before out, and Undo brings it back", () => {
  type Box = { heldStart: unknown; firstFrame: string | null; lastFrame: string | null; continuationClip: unknown };
  const empty: Box = { heldStart: null, firstFrame: null, lastFrame: null, continuationClip: null };
  const deploy = (had: Partial<Box>, prompt = "") => {
    const chosen = { current: { ...empty, ...had } };
    const said: string[] = [];
    let undo = () => {};
    const put = (name: keyof Box) => (next: unknown) => void (chosen.current = { ...chosen.current, [name]: next });
    const openCreate = handler<() => unknown>(PAGE, "openCreate", {
      chosen,
      continued: { current: { dataUrl: "data:last-frame", clipId: "clip-1" } },
      setHeldStart: put("heldStart"),
      setFirstFrame: put("firstFrame"),
      setLastFrame: put("lastFrame"),
      setContinuationClip: put("continuationClip"),
    });
    handler<(args: object) => void>(PAGE, "handleDeployVideoAdapter", {
      busy: null,
      clipHere: false,
      trainedLoraId: () => "style",
      prompt,
      setPrompt: (next: string | ((now: string) => string)) => (prompt = typeof next === "function" ? next(prompt) : next),
      openCreate,
      toast: (text: string, { action }: { action: { onClick: () => void } }) => {
        said.push(text);
        undo = action.onClick;
      },
      quantRevert: { current: null },
      restoredClip: { current: null },
      isH3PipelinePick: () => false,
      loadOrStage: async () => true,
    })({ catalogPath: "/x/style.safetensors", baseRepo: "org/wan", trigger: "in mystyle" });
    return { chosen, said, undo: () => undo(), text: () => prompt };
  };
  const photo = deploy({ firstFrame: "data:photo", lastFrame: "data:end" }, "make the boat sail");
  assert.deepEqual([photo.chosen.current, photo.text(), photo.said.length], [empty, "in mystyle", 1]);
  photo.undo();
  assert.deepEqual(
    [photo.chosen.current, photo.text()],
    [{ ...empty, heldStart: { dataUrl: "data:photo" }, lastFrame: "data:end" }, "make the boat sail"],
  );

  const next = deploy({ firstFrame: "data:last-frame" });
  next.undo();
  assert.deepEqual(next.chosen.current.heldStart, { dataUrl: "data:last-frame", clipId: "clip-1" }, "still the next part of its clip");

  const clip = deploy({ continuationClip: "a clip" });
  assert.deepEqual(clip.chosen.current, empty);
  clip.chosen.current = { ...empty, firstFrame: "data:newer" };
  clip.undo();
  assert.deepEqual(clip.chosen.current, { ...empty, firstFrame: "data:newer" }, "a picture added since stays");

  assert.deepEqual(deploy({}).said, [], "nothing taken out, nothing said");
});

test("a starter's size is a chosen one, so its model does not replace it on arrival", () => {
  const resolutionChosen = { current: false };
  let shown: unknown;
  handler<(entry: object, option: object) => void>(PAGE, "handleStarter", {
    busy: null,
    generating: false,
    currentMediaCatalog: () => ({ starters: [] }),
    showResolution: (size: unknown) => (shown = size),
    resolutionChosen,
  })({ width: 1280, height: 720 }, { id: "x", meta: {} });
  assert.deepEqual([shown, resolutionChosen.current], [[1280, 720], true]);
});

test("a length chosen by hand is still the user's when the page opens again", () => {
  for (const [stored, seconds, kept] of [["2.04", 2, true], ["2.04", 5.2, false], ["", 2, false]] as const) {
    const durationChosen = { current: false };
    let hand: string = stored;
    handler<(params: object) => unknown>(PAGE, "applyVideoPresetParams", {
      restoredClip: { current: null },
      restoredSizeRef: { current: false },
      resolutionChosen: { current: false },
      sizeOfClip: { current: null },
      handSize: { current: null },
      handLength: { current: stored || null },
      durationChosen,
      storeHandLength: (length: string) => (hand = length),
      heldVideoSize: (width: number, height: number) => [width, height],
      presetDurationOptions: () => [],
      videoSizeAspect: () => ({ key: "1:1", portrait: false }),
    })({ width: 832, height: 480, durationSeconds: seconds });
    assert.deepEqual([durationChosen.current, hand], [kept, kept ? stored : ""]);
  }
});

test("the size and the length of a preset of the user's own count as chosen, those of Default do not", () => {
  const Default = { width: 832, height: 480, durationSeconds: 2 };
  for (const named of [true, false]) {
    const [resolutionChosen, durationChosen] = [{ current: !named }, { current: !named }];
    let hand = "";
    handler<(params: object, named?: boolean) => unknown>(PAGE, "applyVideoPresetParams", {
      restoredClip: { current: null },
      restoredSizeRef: { current: false },
      resolutionChosen,
      sizeOfClip: { current: null },
      handSize: { current: null },
      handLength: { current: null },
      durationChosen,
      storeHandLength: (length: string) => (hand = length),
      heldVideoSize: (width: number, height: number) => [width, height],
      presetDurationOptions: () => [],
      videoSizeAspect: () => ({ key: "1:1", portrait: false }),
      videoDefaultRecipe: Default,
    })(named ? { width: 960, height: 544, durationSeconds: 5.2 } : Default, named);
    assert.deepEqual([resolutionChosen.current, durationChosen.current, hand], [named, named, named ? "5.2" : ""]);
  }
});

test("the size saved for a video model is not passed on to the next, and a pick taken back returns the choice", () => {
  for (const former of [true, false]) {
    const resolutionChosen = { current: former };
    const revert: Record<string, unknown> & { size?: { showFormer: () => void } } = { releaseRecipeClaim: () => {} };
    const shown: number[][] = [];
    let undo = () => {};
    const pick = handler<(repo: string, family: string) => void>(PAGE, "applyVideoModelDefaults", {
      quantRevert: { current: revert },
      resolutionChosen,
      resolutionIntentRef: { current: [960, 544] },
      formSettings: { current: { steps: 9, guidance: 1 } },
      modelSeeded: { current: false },
      familySeeded: { current: false },
      pickRecipeSuperseded: { current: null },
      restoredClip: { current: null },
      pickKeepsRestored: () => false,
      explicitFamily: () => null,
      savedSettingsFor: () => ({ steps: 2, guidance: 0, width: 640, height: 384 }),
      sameSettings: () => false,
      showResolution: (size: number[]) => shown.push(size),
      announceModelSettings: (...said: unknown[]) => (undo = said[3] as () => void),
    });
    pick("own/model", "auto");
    assert.deepEqual([shown, resolutionChosen.current], [[[640, 384]], false]);
    undo();
    assert.deepEqual([shown.at(-1), resolutionChosen.current], [[960, 544], former]);
    pick("own/model", "auto");
    pick("own/other", "auto");
    revert.size?.showFormer();
    assert.deepEqual([shown.at(-1), resolutionChosen.current], [[960, 544], former]);
  }
});

test("a restored clip names the LoRAs the loaded model does not hold", () => {
  const loaded = (baked_loras: string[]) => ({ loaded: true, baked_loras }) as never;
  assert.deepEqual(clipLorasNotLoaded(["style", "light"], loaded(["light"])), ["style"]);
  assert.deepEqual(clipLorasNotLoaded(["style"], null), ["style"]);
  assert.deepEqual(clipLorasNotLoaded(undefined, loaded([])), []);
});

test("Restyle's refusal is not replaced by why the job before it failed", async () => {
  for (const [id, shown] of [["old", null], ["new", "Out of memory"]] as const) {
    let error: string | null = null;
    await handler<() => Promise<void>>("features/video/restyle-panel.tsx", "refresh", {
      clipsFor: { current: 0 },
      fetchVideoRestyleProgress: async () => ({ id, phase: "error", error: "Out of memory" }),
      lastJob: { current: null },
      failedBefore: { current: "old" },
      setError: (text: string) => (error = text),
    })();
    assert.equal(error, shown);
  }
});

test("a file name that cannot be found gives the cloud model back", async () => {
  for (const newer of [false, true]) {
    let returned = 0;
    await handler<(repo: string, quant: null) => Promise<boolean>>(PAGE, "loadGgufRepoPick", {
      pickGuard: { claim: () => 1, holds: () => !newer, isLatest: () => !newer },
      isMounted: { current: true },
      quantRevert: { current: null },
      modelSelectionAction: "load",
      runGgufRepoPick,
      resolveDiffusionGgufFilename: async () => null,
      returnToCloud: () => (returned += 1),
    })("org/new-GGUF", null);
    assert.equal(returned > 0, !newer);
  }
});
