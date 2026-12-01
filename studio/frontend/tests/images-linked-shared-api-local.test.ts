// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const api = readSrc("features/images/api.ts");
const page = readSrc("features/images/images-page.tsx");

// Chat, loaded models, video, settings and the hub call these too: they must stay on this machine.
const SHARED = [
  "getDiffusionStatus",
  "unloadDiffusionModel",
  "listDiffusionLoras",
  "getGallery",
  "setGalleryImageFlags",
  "deleteGalleryImage",
];

const body = (name: string) => {
  const at = api.indexOf(`export async function ${name}(`);
  assert.ok(at > 0, name);
  return api.slice(at, api.indexOf("\n}\n", at));
};

test("shared Images calls stay on this machine unless a machine is passed", () => {
  for (const name of [...SHARED, "getDiffusionDownloadPlan"]) {
    const fn = body(name);
    assert.match(fn, /machine: string \| null = null/, name);
    assert.ok(fn.includes("at(machine, "), name);
    assert.ok(!/\bip\(/.test(fn), `${name} still follows the Images page's machine`);
  }
});

test("the Images page takes the shared calls routed to its machine", () => {
  const imported = page.slice(page.lastIndexOf("import {", page.indexOf('} from "./api";')), page.indexOf('} from "./api";'));
  for (const name of SHARED) {
    assert.ok(!new RegExp(`\\b${name},`).test(imported), `${name} imported unrouted`);
    assert.ok(api.includes(`  ${name}: (`), `${name} missing from onImagesMachine`);
  }
  assert.match(page, /const \{[\s\S]*?\} = onImagesMachine;/);
});

test("a linked machine gets no local GPU pin and no Add to project", () => {
  assert.match(page, /const gpuChoices = imagesMachine \? NO_GPU_CHOICES : localGpuChoices;/);
  assert.match(page, /addToProject: imagesMachine \? undefined : addGalleryImageToProject,/);
  assert.equal((page.match(/imagesMachine\s+\? undefined\s+: \(projectId\) => addGalleryImageToProject/g) ?? []).length, 2);
});

test("a machine switch drops adapter picks and refetches the adapter catalogs", () => {
  const at = page.indexOf("const switchImagesMachine = useCallback(");
  const helper = page.slice(at, page.indexOf("[loadGallery, refreshStatus]", at));
  assert.ok(helper.includes("setLoras([]);") && helper.includes('setControlnetId("");'));
  assert.match(page, /\}, \[loraCapable, status\?\.family, loraRefreshKey, imagesMachine\]\);/);
  assert.match(page, /\}, \[controlnetSupported, status\?\.family, imagesMachine\]\);/);
});

test("the local VRAM budget slider is hidden on a linked machine", () => {
  assert.match(page, /!external && !imagesMachine && imageGpuDevices\.length > 0 && \(\s+<VramBudgetControl/);
});

test("prompt enhancement and embeddings follow the Images page's machine", () => {
  const upsampler = readSrc("features/images/prompt-upsampler-api.ts");
  assert.equal((upsampler.match(/authFetch\(ip\(/g) ?? []).length, (upsampler.match(/authFetch\(/g) ?? []).length);
  assert.match(page, /<EnhancePromptControls\s+key=\{imagesMachine \?\? ""\}/);
  assert.match(page, /<EmbeddingsField\s+key=\{imagesMachine \?\? ""\}/);
});

test("linked reloads skip local staging and remote evictions stay off local runtime events", () => {
  assert.match(page, /const linkedOrReloadSource = \(repoId: string\) =>\s+getImagesMachine\(\) \? \("local" as const\) : reloadSource\(repoId\);/);
  assert.doesNotMatch(page, /loadOrStage\([^)]*\breloadSource\(/);
  assert.equal((page.match(/linkedOrReloadSource\(l\.repoId\)/g) ?? []).length, 2);
  assert.match(page, /if \(!getImagesMachine\(\)\) resyncEvicted\(pendingEvicted\.current, "image"\);/);
});

test("download plans stay on this machine, where staging downloads", () => {
  const imported = page.slice(page.lastIndexOf("import {", page.indexOf('} from "./api";')), page.indexOf('} from "./api";'));
  assert.match(imported, /\bgetDiffusionDownloadPlan,/);
  assert.doesNotMatch(page, /getDiffusionDownloadPlan,\n[^}]*\} = onImagesMachine;/);
});

test("a download-only pick never moves the page, and the first linked load drops local GPU and LoRA picks", () => {
  assert.match(page, /if \(!downloadOnlyPick && machine !== getImagesMachine\(\)\) \{/);
  assert.match(page, /const samePicks = adaptersMachine\.current === machine;\s+const baked = samePicks \? bakedLorasFor\(repoId, preserveSelection\) : \[\];/);
  assert.match(page, /!machine &&\s+selectedGpu !== "auto" &&\s+localGpuChoices\.some/);
});

test("a trained adapter deploys on this machine, and local ejects leave a linked load alone", () => {
  const deploy = page.slice(page.indexOf("const handleDeployAdapter = useCallback("));
  const toLocal = deploy.indexOf("switchImagesMachine(null);");
  assert.ok(toLocal > 0 && toLocal < deploy.indexOf("void handleLoad("));
  assert.match(page, /subscribeModelEjected\("image", \(\) => \{\s+\/\/[^\n]*\n\s+if \(getImagesMachine\(\)\) return;\s+dropResidentState\(\);/);
});

test("component file picks stay with their machine", () => {
  const at = page.indexOf("const switchImagesMachine = useCallback(");
  const helper = page.slice(at, page.indexOf("[loadGallery, refreshStatus]", at));
  for (const line of ['setTextEncoderFiles("");', 'setVaeFile("");', "componentFieldsOwner.current = {};"]) {
    assert.ok(helper.includes(line), line);
  }
  const pick = page.slice(page.indexOf("const pickComponentFiles = useCallback("));
  const stale = pick.indexOf("if (adaptersMachine.current !== machine) return {};");
  // Before both destinations: switching back to this machine must not carry a linked machine's paths.
  assert.ok(stale > 0 && stale < pick.indexOf("if (machine) {") && stale < pick.indexOf("componentFilesForModel("));
  assert.match(page, /if \(!samePicks\) return undefined;/);
  assert.match(page, /vae_file: \(samePicks && vaeFile\.trim\(\)\) \|\| undefined,/);
});

test("a non-owner's restored linked target falls back to this machine", () => {
  const machines = readSrc("features/model-picker/linked/linked-machines.ts");
  assert.match(machines, /if \(!isAccountOwner\(\)\) useLinkedMachinesStore\.setState\(\{ instances: \[\], loadedAt: Date\.now\(\) \}\);/);
});

test("a linked load leaves this machine's model and component recall alone", () => {
  assert.match(page, /if \(getImagesMachine\(\) \|\| !matchesRememberedModel\(target, loaded\)\) return;/);
});

test("linked loads skip the local load notice and this machine's component reconciliation", () => {
  const load = body("loadDiffusionModel");
  const linked = load.indexOf("if (imagesMachine) return start();");
  assert.ok(linked > 0 && linked < load.indexOf("withBackgroundLoadNotice("));
  assert.match(page, /if \(getImagesMachine\(\) \|\| componentsReconciled\.current \|\| initialLoadProbe === "pending"\) return;/);
  assert.match(page, /if \(getImagesMachine\(\) \|\| initialLoadProbe === "pending" \|\| busy === "loading"\) return;/);
});

test("a generation sequence stops when the page leaves its machine and drops late replies", () => {
  const loop = page.slice(page.indexOf("const runMachine = getImagesMachine();"));
  assert.ok(loop.length > 0);
  assert.match(loop, /!sameMachine\(\) \|\|\s+!shouldContinueGenerating\(/);
  const reply = loop.indexOf("if (!isMounted.current || !sameMachine()) break;\n        // Sorted, not prepended");
  assert.ok(reply > 0 && reply < loop.indexOf("setImages((prev) => mergeGenerated(prev, res.images));"));
});

test("a Library arrival opens on this machine, and a stale load's compensating unload stays on its machine", () => {
  const routed = page.slice(page.indexOf("    if (!routedItem) return;"));
  assert.ok(routed.indexOf("switchImagesMachine(null);") < routed.indexOf("loadGalleryUntil("));
  assert.match(page, /if \(startLoad === loadSeq\.current && getImagesMachine\(\) === loadMachine\) \{/);
});

test("SAM 3 readiness and segmentation follow the Images page's machine", () => {
  const segment = readSrc("features/images/mask-segment-api.ts");
  assert.equal((segment.match(/authFetch\(ip\(/g) ?? []).length, (segment.match(/authFetch\(/g) ?? []).length);
  assert.match(page, /useDetailerSegmenter\(detailerCapable, `\$\{imagesMachine \?\? ""\}\|/);
});

test("Generate leaves this machine's recall alone, and Settings edits refresh the shared instance list", () => {
  const generate = page.slice(page.indexOf("const handleGenerateWithRecall = useCallback("));
  const guard = generate.indexOf("!getImagesMachine() &&");
  assert.ok(guard > 0 && guard < generate.indexOf("rememberImageModel(model);"));
  const section = readSrc("features/settings/components/linked-instances-section.tsx");
  assert.equal((section.match(/void refreshLinkedMachines\(true\);/g) ?? []).length, 4);
});

test("a linked machine never loads this machine's recalled build, and a switch drops the old resident status", () => {
  assert.match(page, /if \(getImagesMachine\(\) \|\| !rememberedModel \|\| !prompt\.trim\(\)\) \{/);
  const at = page.indexOf("const switchImagesMachine = useCallback(");
  const helper = page.slice(at, page.indexOf("[loadGallery, refreshStatus]", at));
  assert.ok(helper.includes("statusTicket.current += 1;") && helper.includes("setStatus(null);"));
});

test("a restored linked target starts with no locally recalled component paths", () => {
  assert.match(page, /rememberedModel && !getImagesMachine\(\) \? seedImageComponents\(rememberedModel\) : \{\}/);
});

test("linked machines keep their own precision choices and refresh GGUF variants per expansion", () => {
  assert.match(page, /if \(imagesMachine\) return;\s+setTransformerQuant\(\(v\) => nvfp4SelectionFallback/);
  assert.match(page, /const nvfp4Offered = imagesMachine !== null \|\| nvfp4Diffusion;/);
  const panel = readSrc("features/model-picker/linked/linked-models-panel.tsx");
  assert.match(panel, /linkedGgufVariants\(instanceId, repoId, true\)/);
});

test("the Images queue resets and fences its polls when the page changes machine", () => {
  const hook = readSrc("features/images/use-image-queue.ts");
  assert.match(hook, /if \(id < applied\.current \|\| asked !== getImagesMachine\(\)\) return;/);
  assert.match(hook, /applied\.current = \+\+issued\.current;\s+jobsRef\.current = \[\];\s+setJobs\(\[\]\);/);
  assert.match(page, /\}, imagesMachine\);\n  const queueRunningId/);
});

test("a run retired by a machine fallback cleans only its own poll and leaves the next run's state alone", () => {
  const run = page.slice(page.indexOf("const myRun = ++runToken.current;"));
  const fin = run.slice(run.indexOf("    } finally {\n      clearInterval(pollTimer);"));
  assert.ok(fin.length > 0);
  assert.ok(fin.indexOf("if (runToken.current === myRun) {") < fin.indexOf('setBusy((prev) => (prev === "generating" ? null : prev));'));
  const gone = page.slice(page.indexOf("    if (!imagesMachineGone) return;"));
  assert.ok(gone.indexOf("resetStopState();") < gone.indexOf("switchImagesMachine(null);"));
});

test("a linked machine's images cannot be archived here, and a retired load's failure leaves the next load alone", () => {
  assert.match(page, /archive: imagesMachine \? undefined : \(id\) => void handleArchive\(id\),/);
  assert.match(page, /onToggleArchive=\{imagesMachine \? undefined : \(\) => void handleArchive\(selected\.id\)\}/);
  const menu = readSrc("components/gallery-item-menu.tsx");
  assert.match(menu, /\{onToggleArchive \? \(/);
  const load = page.slice(page.indexOf("const handleLoad = useCallback("));
  const fence = load.indexOf("if (getImagesMachine() !== loadMachine) return settle(false);");
  assert.ok(fence > 0 && fence < load.indexOf("clearPendingImageLoad();"));
});

test("a Hub arrival loads on this machine, where it downloads, or is refused while the linked machine is busy", () => {
  const routed = page.slice(page.indexOf("const wanted = routeSearch?.model;"));
  const guard = routed.indexOf("if (getImagesMachine()) {");
  assert.ok(guard > 0 && guard < routed.indexOf("switchImagesMachineRef.current(null);"));
  assert.ok(routed.indexOf("switchImagesMachineRef.current(null);") < routed.indexOf("loadOrStage(pick.repoId"));
  assert.ok(routed.indexOf("switchImagesMachineRef.current(null);") < routed.indexOf("loadGgufRepoPick("));
  assert.match(page, /switchImagesMachineRef\.current = switchImagesMachine;/);
});

test("a linked machine's cached vendor checkout counts as its catalog row, as in the local picker", () => {
  const panel = readSrc("features/model-picker/linked/linked-models-panel.tsx");
  assert.match(panel, /\[artifact\.repoId, artifact\.upstreamRepoId\]\.find\(/);
  assert.match(panel, /artifacts: g\.artifacts\.filter\(\(a\) => cachedIdOf\(a\) !== null\),/);
  assert.match(panel, /onPickImage\(cachedId \?\? artifact\.repoId, \{/);
});

test("a resumed progress poll that outlives its run or machine leaves the next run alone", () => {
  const resume = page.slice(page.indexOf("const resumeGeneratePoll = useCallback("));
  const fence = resume.indexOf("if (runToken.current !== token || getImagesMachine() !== machine) return;");
  assert.ok(fence > 0 && fence < resume.indexOf('setBusy((prev) => (prev === "generating" ? null : prev));'));
  assert.ok(resume.indexOf("const token = runToken.current;") < fence);
});

test("a queue submission stays on its machine and holds the page's machine until it lands", () => {
  assert.match(page, /for \(let i = 0; i < runs && getImagesMachine\(\) === queueMachine; i\+\+\)/);
  assert.equal((page.match(/queueRunningId !== null \|\| enqueuing\.current > 0/g) ?? []).length, 3);
  const queue = page.slice(page.indexOf("const handleQueue = useCallback("));
  const held = queue.indexOf("enqueuing.current += 1;");
  assert.ok(held > 0 && held < queue.indexOf("await handleGenerate(true);"));
  assert.ok(queue.indexOf("await imageQueue.refresh();") < queue.indexOf("enqueuing.current -= 1;"));
});

test("a load's engine follows the destination machine, not the previous one's select or saved choices", () => {
  const fn = page.slice(page.indexOf("const engineFor = useCallback("));
  const stale = fn.indexOf("if (machine !== getImagesMachine()) return undefined;");
  assert.ok(stale > 0 && stale < fn.indexOf("if (advanced.engine)"));
  assert.match(fn, /target && target === key \? choice : machine \? undefined : stored\[target\]/);
});

test("queued pin and reorder mutations keep the machine they were clicked on, and linked images take no Library favorites", () => {
  assert.match(page, /const machine = getImagesMachine\(\);\s+await serializeById\("image-pin", \(\) => setGalleryImageFlags\(id, \{ pinned \}, machine\)\);/);
  assert.match(page, /const machine = getImagesMachine\(\);\s+const record = await serializeById\("image-pin", \(\) => moveGalleryImage\(id, afterId, machine\)\);/);
  assert.match(readSrc("features/images/images-page-api.ts"), /at\(machine, `\/api\/inference\/images\/gallery\/\$\{encodeURIComponent\(id\)\}\/move`\)/);
  assert.match(page, /toggleFavorite: imagesMachine \? undefined : toggleFavorite,/);
  assert.match(page, /onToggleFavorite: imagesMachine \? undefined : \(\) => toggleFavorite\(`image:\$\{viewerImage\.id\}`\),/);
  assert.match(page, /onToggleFavorite=\{imagesMachine \? undefined : \(\) => toggleFavorite\(`image:\$\{selected\.id\}`\)\}/);
});

test("a linked machine offers its own dense precision schemes", () => {
  assert.match(page, /\.\.\.\(imagesMachine !== null \|\| hostOffersDensePrecision\(hostClass\)/);
});

test("a linked load never rewrites this machine's saved engine history", () => {
  assert.match(page, /if \(!getImagesMachine\(\)\) setEngineChoices\(\(all\) => rememberLoadedEngine\(all, next\)\);/);
  assert.match(page, /if \(!getImagesMachine\(\) && loaded\.loaded && loaded\.model_kind === "gguf"\) \{/);
  assert.equal((page.match(/setEngineChoices\(/g) ?? []).length, 2);
});
