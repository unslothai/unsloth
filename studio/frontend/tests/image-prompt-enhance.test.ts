// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import {
  ENHANCE_PROMPT_HINT,
  enhancePromptRequestField,
  enhanceRestoreFor,
  enhancementNotice,
  ENHANCE_UNSUPPORTED_FAMILY,
  overrideAfterFamilyChange,
  previewSignature,
  hasEnhancedPrompt,
  parsePromptUpsamplerStatus,
  upsamplerMemoryNote,
  PROMPT_UPSAMPLER_ROUTES,
  promptUpsamplerCapability,
  readEnhanceChoices,
  resolveEnhancePrompt,
  shouldWarmUpsampler,
  upsamplerDownloadBytes,
  WARM_RETRY_DELAY_MS,
  WARM_RETRY_LIMIT,
  WARM_RETRY_OUTCOMES,
  upsamplerDownloadFraction,
  upsamplerNeedsDownload,
  upsamplerServesEarlierQuant,
  upsamplerVariantFor,
  withEnhanceChoice,
} from "../src/features/images/lib/prompt-enhance.ts";
import { importedRecipe, recipeSettings } from "../src/features/images/lib/image-metadata.ts";

const FLUX3 = { loaded: true, family: "flux.3-klein", supports_prompt_upsampler: true, prompt_upsampler_default: true };
const SDXL = { loaded: true, family: "sdxl", supports_prompt_upsampler: false, prompt_upsampler_default: false };

test("the toggle defaults to the family default and is off for families without an upsampler", () => {
  const flux = promptUpsamplerCapability(FLUX3);
  assert.deepEqual(flux, { supported: true, defaultOn: true });
  assert.equal(resolveEnhancePrompt({ capability: flux, stored: undefined }), true);

  const offByDefault = promptUpsamplerCapability({ ...FLUX3, prompt_upsampler_default: false });
  assert.equal(resolveEnhancePrompt({ capability: offByDefault, stored: undefined }), false);

  for (const status of [SDXL, null, undefined, { loaded: true }, { ...FLUX3, loaded: false }]) {
    const cap = promptUpsamplerCapability(status);
    assert.equal(cap.supported, false);
    assert.equal(resolveEnhancePrompt({ capability: cap, stored: true, override: true }), false);
  }
  assert.equal(promptUpsamplerCapability(FLUX3, true).supported, false);
});

test("a stored choice beats the default, and a restore override beats both", () => {
  const cap = promptUpsamplerCapability(FLUX3);
  assert.equal(resolveEnhancePrompt({ capability: cap, stored: false }), false);
  assert.equal(resolveEnhancePrompt({ capability: cap, stored: false, override: true }), true);
  assert.equal(resolveEnhancePrompt({ capability: cap, stored: true, override: false }), false);
  assert.equal(resolveEnhancePrompt({ capability: cap, stored: undefined, override: null }), true);
});

test("the choice persists per family and a choice equal to the default is not stored", () => {
  const { store } = installLocalStorageFake();
  assert.deepEqual(readEnhanceChoices(), {});
  let choices = withEnhanceChoice({}, "flux.3-klein", false, true);
  assert.deepEqual(choices, { "flux.3-klein": false });
  choices = withEnhanceChoice(choices, "flux.3-klein-base", false, true);
  assert.deepEqual(readEnhanceChoices(), { "flux.3-klein": false, "flux.3-klein-base": false });
  choices = withEnhanceChoice(choices, "flux.3-klein", true, true);
  assert.deepEqual(readEnhanceChoices(), { "flux.3-klein-base": false });
  assert.equal(withEnhanceChoice(choices, "", true, false), choices);
  store.set("unsloth:images:enhance-prompt-by-family", "not json");
  assert.deepEqual(readEnhanceChoices(), {});
  store.set("unsloth:images:enhance-prompt-by-family", JSON.stringify({ a: true, b: "yes", c: 1 }));
  assert.deepEqual(readEnhanceChoices(), { a: true });
});

test("enhance_prompt is sent only when the loaded family supports it", () => {
  assert.deepEqual(enhancePromptRequestField(promptUpsamplerCapability(FLUX3), true), { enhance_prompt: true });
  assert.deepEqual(enhancePromptRequestField(promptUpsamplerCapability(FLUX3), false), { enhance_prompt: false });
  assert.deepEqual(enhancePromptRequestField(promptUpsamplerCapability(SDXL), false), {});
  assert.deepEqual(enhancePromptRequestField(promptUpsamplerCapability(null), true), {});
  const page = readSrc("features/images/images-page.tsx");
  const call = page.slice(page.indexOf("const requestFor = (i: number)"));
  assert.match(call.slice(0, 4000), /\.\.\.enhancePromptRequestField\(upsamplerCapability, enhanceOn && exact === null\)/);
});

test("recipe restore: an applied run restores the user's prompt with the toggle on, or the caption with it off", () => {
  const applied = {
    prompt: "a cat",
    enhanced_prompt: "A photograph of a ginger cat sitting on a windowsill.",
    prompt_enhancement: "applied",
  };
  assert.deepEqual(enhanceRestoreFor(applied), { prompt: "a cat", enhance: true });
  assert.deepEqual(enhanceRestoreFor(applied, true), {
    prompt: "A photograph of a ginger cat sitting on a windowsill.",
    enhance: false,
  });
  assert.deepEqual(enhanceRestoreFor({ prompt: "a cat", prompt_enhancement: "off" }), { prompt: "a cat", enhance: false });
  assert.deepEqual(enhanceRestoreFor({ prompt: "a cat", prompt_enhancement: "unavailable" }, true), {
    prompt: "a cat",
    enhance: true,
  });
  assert.deepEqual(enhanceRestoreFor({ prompt: "a cat" }), { prompt: "a cat", enhance: null });
  assert.deepEqual(enhanceRestoreFor({ prompt: "a cat", prompt_enhancement: null }, true), {
    prompt: "a cat",
    enhance: null,
  });
  assert.deepEqual(enhanceRestoreFor({ prompt: "a cat", enhanced_prompt: "  ", prompt_enhancement: "applied" }, true), {
    prompt: "a cat",
    enhance: true,
  });
  assert.equal(hasEnhancedPrompt(applied), true);
  assert.equal(hasEnhancedPrompt({ prompt: "a cat", enhanced_prompt: "a cat" }), false);
  assert.equal(hasEnhancedPrompt({ prompt: "a cat" }), false);
});

test("an embedded recipe carries the enhancement fields through to restore", () => {
  const recipe = importedRecipe({
    recipe: JSON.stringify({
      prompt: "a cat",
      enhanced_prompt: "A ginger cat.",
      prompt_enhancement: "applied",
      width: 1024,
      height: 1024,
      steps: 16,
      guidance: 1,
      seed: 3,
    }),
  });
  assert.ok(recipe);
  const settings = recipeSettings(recipe, { width: 1024, height: 1024, steps: 8, guidance: 0 });
  assert.equal(settings.enhanced_prompt, "A ginger cat.");
  assert.equal(settings.prompt_enhancement, "applied");
  const bogus = importedRecipe({ recipe: JSON.stringify({ prompt: "x", prompt_enhancement: "maybe" }) });
  assert.ok(bogus);
  assert.equal(recipeSettings(bogus, { width: 1, height: 1, steps: 1, guidance: 0 }).prompt_enhancement, null);
});

test("status parsing tolerates missing and malformed fields", () => {
  const full = parsePromptUpsamplerStatus({
    supported: true,
    downloaded: false,
    loaded: false,
    repo: "unsloth/FLUX.3-prompt-upsampler-GGUF",
    filename: "upsampler-Q4_K_M.gguf",
    size_bytes: 5_600_000_000,
    mmproj_size_bytes: 900_000_000,
    mmproj_downloaded: false,
    download: { downloading: true, model: "x", error: null, bytes_total: 200, bytes_done: 50, download_id: "d1" },
  });
  assert.equal(full.supported, true);
  assert.equal(full.size_bytes, 5_600_000_000);
  assert.equal(full.download.downloading, true);
  assert.equal(full.download.download_id, "d1");
  assert.equal(upsamplerDownloadFraction(full.download), 0.25);
  assert.equal(upsamplerDownloadBytes(full), 6_500_000_000);
  assert.equal(upsamplerDownloadBytes({ ...full, mmproj_downloaded: true }), 5_600_000_000);
  // Model cached, projector missing: Download stays offered and fetches only the projector.
  const noProjector = { ...full, downloaded: true };
  assert.equal(upsamplerNeedsDownload(noProjector), true);
  assert.equal(upsamplerDownloadBytes(noProjector), 900_000_000);
  assert.equal(upsamplerNeedsDownload({ ...noProjector, mmproj_downloaded: true, current_downloaded: true }), false);
  assert.equal(upsamplerNeedsDownload({ ...full, supported: false }), false);

  const earlier = parsePromptUpsamplerStatus({
    supported: true,
    downloaded: true,
    mmproj_downloaded: true,
    filename: "upsampler-Q4_K_M.gguf",
    size_bytes: 5_600_000_000,
    mmproj_size_bytes: 900_000_000,
    current_downloaded: false,
    current_missing_bytes: 5_900_000_000,
  });
  assert.equal(upsamplerServesEarlierQuant(earlier), true);
  assert.equal(upsamplerNeedsDownload(earlier), true);
  assert.equal(upsamplerDownloadBytes(earlier), 5_900_000_000);
  assert.equal(upsamplerNeedsDownload({ ...earlier, override: true }), false);
  const current = parsePromptUpsamplerStatus({ ...earlier, current_downloaded: true, current_missing_bytes: 0 });
  assert.equal(upsamplerNeedsDownload(current), false);
  assert.equal(upsamplerServesEarlierQuant(current), false);
  const modelOnly = parsePromptUpsamplerStatus({
    ...earlier,
    mmproj_downloaded: false,
    current_filename: "upsampler-UD-Q4_K_XL.gguf",
    current_missing_bytes: 6_888_000_000,
  });
  assert.equal(upsamplerServesEarlierQuant(modelOnly), true);
  assert.equal(upsamplerNeedsDownload(modelOnly), true);
  assert.equal(upsamplerDownloadBytes(modelOnly), 6_888_000_000);
  const currentNoProjector = { ...modelOnly, filename: "upsampler-UD-Q4_K_XL.gguf", current_missing_bytes: 900_000_000 };
  assert.equal(upsamplerServesEarlierQuant(currentNoProjector), false);
  assert.equal(upsamplerDownloadBytes(currentNoProjector), 900_000_000);
  // An unreported current_filename with no projector counts as the projector-only case.
  assert.equal(upsamplerServesEarlierQuant({ ...modelOnly, current_filename: "" }), false);
  const olderBackend = parsePromptUpsamplerStatus({ supported: true, downloaded: true, mmproj_downloaded: true });
  assert.equal(olderBackend.current_downloaded, true);
  assert.equal(upsamplerNeedsDownload(olderBackend), false);

  const empty = parsePromptUpsamplerStatus(null);
  assert.deepEqual(
    { supported: empty.supported, downloaded: empty.downloaded, size: empty.size_bytes, repo: empty.repo },
    { supported: false, downloaded: false, size: 0, repo: "" },
  );
  assert.equal(empty.download.downloading, false);
  assert.equal(upsamplerDownloadFraction(empty.download), null);

  const junk = parsePromptUpsamplerStatus({ supported: "yes", size_bytes: -4, download: "nope" });
  assert.equal(junk.supported, false);
  assert.equal(junk.size_bytes, 0);
  assert.equal(junk.download.bytes_total, null);
  assert.equal(
    upsamplerDownloadFraction({ ...full.download, bytes_total: 100, bytes_done: 500 }),
    1,
  );
});

test("routes live in one place; variant and notices", () => {
  for (const route of Object.values(PROMPT_UPSAMPLER_ROUTES)) {
    assert.match(route, /^\/api\/inference\/images\/prompt-upsampler\//);
  }
  const api = readSrc("features/images/api.ts");
  assert.doesNotMatch(api, /"\/api\/inference\/images\/prompt-upsampler/);
  assert.equal(upsamplerVariantFor("flux.3-klein-base"), "base");
  assert.equal(upsamplerVariantFor("flux.3-klein"), "distilled");
  assert.equal(upsamplerVariantFor(null), "distilled");
  assert.equal(enhancementNotice("unavailable"), null);
  assert.ok(enhancementNotice("failed"));
  assert.equal(enhancementNotice("applied"), null);
  assert.equal(enhancementNotice("off"), null);
  assert.equal(enhancementNotice(undefined), null);
  assert.doesNotMatch(ENHANCE_PROMPT_HINT, /—/);
  assert.doesNotMatch(readSrc("features/images/prompt-enhance-panel.tsx"), /—/);
  assert.doesNotMatch(readSrc("features/images/lib/prompt-enhance.ts"), /—/);
});

test("a preview caption goes stale when the prompt, the variant or a reference image changes", () => {
  const base = { prompt: "make it night", variant: "distilled" as const, reference_images: ["data:image/png;base64,AAAA"] };
  const sig = previewSignature(base);
  assert.equal(previewSignature({ ...base, prompt: "  make it night " }), sig);
  assert.notEqual(previewSignature({ ...base, prompt: "make it day" }), sig);
  assert.notEqual(previewSignature({ ...base, variant: "base" }), sig);
  assert.notEqual(previewSignature({ ...base, reference_images: ["data:image/png;base64,BBBB"] }), sig);
  assert.notEqual(previewSignature({ prompt: base.prompt, variant: base.variant }), sig);
  // Same length and the same 48 characters at each end: only the body differs.
  const head = "data:image/png;base64," + "A".repeat(60);
  const tail = "Z".repeat(60);
  assert.notEqual(
    previewSignature({ ...base, reference_images: [head + "QQQQ" + tail] }),
    previewSignature({ ...base, reference_images: [head + "RRRR" + tail] }),
  );
});

test("overrides offer no download", () => {
  const status = parsePromptUpsamplerStatus({ supported: true, downloaded: true, mmproj_downloaded: false, override: true });
  assert.equal(status.override, true);
  assert.equal(upsamplerNeedsDownload(status), false);
});

test("a family change consumes the one-off override instead of leaving it dormant", () => {
  const unloaded = { family: "", on: false };
  const bound = overrideAfterFamilyChange(unloaded, "flux.3-klein");
  assert.deepEqual(bound, { family: "flux.3-klein", on: false });
  assert.equal(overrideAfterFamilyChange(bound, "flux.3-klein"), bound);
  assert.equal(overrideAfterFamilyChange(bound, "flux.3-klein-base"), null);
  assert.equal(overrideAfterFamilyChange(null, "flux.3-klein"), null);
  assert.equal(overrideAfterFamilyChange(bound, ENHANCE_UNSUPPORTED_FAMILY), null);
  assert.equal(overrideAfterFamilyChange(unloaded, ENHANCE_UNSUPPORTED_FAMILY), unloaded);
});

test("the upsampler warms only while Enhance is on and its files are ready", () => {
  const ready = parsePromptUpsamplerStatus({ supported: true, downloaded: true, mmproj_downloaded: true });
  assert.equal(shouldWarmUpsampler(true, ready), true);
  assert.equal(shouldWarmUpsampler(false, ready), false);
  assert.equal(shouldWarmUpsampler(true, null), false);
  assert.equal(shouldWarmUpsampler(true, { ...ready, downloaded: false }), false);
  assert.equal(shouldWarmUpsampler(true, { ...ready, supported: false }), false);
  assert.equal(shouldWarmUpsampler(true, { ...ready, download: { ...ready.download, downloading: true } }), false);
  assert.equal(PROMPT_UPSAMPLER_ROUTES.warm, "/api/inference/images/prompt-upsampler/warm");
  const panel = readSrc("features/images/prompt-enhance-panel.tsx");
  assert.match(panel, /warmPromptUpsampler\(controller\.signal\)[\s\S]{0,600}\}, \[warm, modelKey\]\)/);
  // Only transient declines are retried; memory and placement declines are not.
  for (const outcome of ["generating", "loading", "gpu", "busy"]) assert.ok(WARM_RETRY_OUTCOMES.has(outcome));
  for (const outcome of ["tight", "memory", "placement", "shared", "loaded", "scheduled"]) {
    assert.ok(!WARM_RETRY_OUTCOMES.has(outcome), outcome);
  }
  assert.ok(WARM_RETRY_LIMIT * WARM_RETRY_DELAY_MS <= 5 * 60_000);
  assert.match(panel, /WARM_RETRY_OUTCOMES\.has\(outcome\)/);
  assert.equal(PROMPT_UPSAMPLER_ROUTES.release, "/api/inference/images/prompt-upsampler/release");
  assert.match(panel, /if \(wasEnabled\.current && !enabled\) releasePromptUpsampler\(\)/);
  // A warm start awaits any pending release, which could otherwise stop the server it asked for.
  const api = readSrc("features/images/prompt-upsampler-api.ts");
  assert.match(api, /warmPromptUpsampler[\s\S]{0,200}await pendingRelease;[\s\S]{0,120}authFetch\(PROMPT_UPSAMPLER_ROUTES\.warm/);
  assert.match(api, /pendingRelease = release\.catch/);
  // A reload of the same repo and file stops the upsampler, so modelKey includes the load.
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /modelKey=\{`\$\{status\?\.repo_id \?\? ""\}\|\$\{status\?\.gguf_filename \?\? ""\}\|\$\{loadEpoch\}`\}/);
  assert.match(page, /if \(wasLoading\.current && busy !== "loading"\) setLoadEpoch/);
});

test("too little free GPU memory is said before the download and after a picture", () => {
  const short = { fits: false, needs_free_bytes: 5_010_000_000, free_bytes: 3_880_000_000 };
  const status = parsePromptUpsamplerStatus({ supported: true, downloaded: true, memory: short });
  const note = upsamplerMemoryNote(status);
  assert.match(note ?? "", /needs about 5\.0 GB of free GPU memory and 3\.9 GB is free now/);
  assert.equal(enhancementNotice("unavailable", status)?.description, note);
  const roomy = parsePromptUpsamplerStatus({ supported: true, downloaded: true, memory: { ...short, fits: true } });
  assert.equal(upsamplerMemoryNote(roomy), null);
  assert.match(enhancementNotice("unavailable", roomy)?.description ?? "", /could not start/);
  for (const memory of [undefined, { fits: null }]) {
    const quiet = parsePromptUpsamplerStatus({ supported: true, downloaded: true, memory });
    assert.equal(upsamplerMemoryNote(quiet), null);
    assert.equal(enhancementNotice("unavailable", quiet), null);
  }
  assert.equal(enhancementNotice("unavailable", parsePromptUpsamplerStatus({ supported: true, memory: short })), null);
  assert.equal(enhancementNotice("unavailable"), null);
});

test("the free memory is read again after a load, a switch and a picture without the upsampler", () => {
  const panel = readSrc("features/images/prompt-enhance-panel.tsx");
  assert.match(panel, /usePromptUpsamplerStatus\(true, family, `\$\{modelKey\}\|\$\{enabled\}\|\$\{unenhancedRuns\}`\)/);
  assert.match(panel, /\[active, tick, family, readKey\]/);
});

test("viewer pins need the complete instruction even with prompt enhancement off", () => {
  const image = { prompt: "blue, red", enhanced_prompt: "At pin 1: blue\nAt pin 2: red", prompt_enhancement: "off" };
  const viewer = { ...image, sources: { viewer_marked: true } };
  assert.deepEqual(enhanceRestoreFor(viewer), { prompt: image.enhanced_prompt, enhance: false });
  assert.deepEqual(enhanceRestoreFor(image), { prompt: image.prompt, enhance: false });
});

test("a picture can make Generate skip enhancement even when Create fits", () => {
  const memory = {
    fits: true,
    needs_free_bytes: 5_011_442_600,
    edit_needs_free_bytes: 5_929_608_584,
    free_bytes: 5_368_709_120,
  };
  const fresh = parsePromptUpsamplerStatus({ supported: true, memory });
  assert.equal(upsamplerNeedsDownload(fresh), true);
  assert.equal(upsamplerMemoryNote(fresh), null);
  const note = upsamplerMemoryNote(fresh, true);
  assert.match(note ?? "", /needs about 5[.]9 GB of free GPU memory and 5[.]4 GB is free/);
  assert.equal(enhancementNotice("unavailable", { ...fresh, downloaded: true }, true)?.description, note);
  const old = parsePromptUpsamplerStatus({ memory: { ...memory, edit_needs_free_bytes: undefined } });
  assert.equal(upsamplerMemoryNote(old, true), null);
});
