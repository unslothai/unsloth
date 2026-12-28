// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const host = readSrc("features/audio/audio-page.tsx");
const slot = readSrc("features/audio/hooks/use-audio-model-slot.ts");
const handoff = readSrc("features/audio/hooks/use-audio-handoff.ts");
const generation = readSrc("features/audio/hooks/use-speech-generation.ts");
const gallery = readSrc("features/audio/hooks/use-audio-gallery.tsx");
const tour = readSrc("features/audio/tour/steps.tsx");

test("the host calls its hooks in the order their effects ran in the single page", () => {
  const order = [
    "useSttSidecar(",
    "useTranscription(",
    "useAudioGallery(",
    "useAudioModelSlot(",
    "useSpeechGeneration(",
    "useAudioHandoff(",
  ].map((call) => host.indexOf(call));
  assert.ok(order.every((at) => at > 0), String(order));
  assert.deepEqual([...order].sort((a, b) => a - b), order);
  assert.ok(host.indexOf("// Resync on activation") < host.indexOf("useAudioModelSlot("));
});

test("only the page commits a workflow; the sidebar's request goes through the same gate", () => {
  assert.match(
    host,
    /if \(!active \|\| requestedWorkflow === null \|\| busy === "generating"\) return;\s*transitionWorkflow\(requestedWorkflow\);\s*\}, \[active, busy, requestedWorkflow, transitionWorkflow\]\);/,
  );
  assert.doesNotMatch(host, /clearRequestedWorkflow\(\)/);
  assert.match(
    slot,
    /\} else if \(!transitionMode\(slotForWorkflow\(next\)\)\) \{\s*return false;\s*\}\s*store\.commitWorkflow\(next\);/,
  );
  assert.match(host, /mode === "transcribe" \? "transcribe" : musicGeneration \? "music" : "speak"/);
});

test("a loaded model opens the page that fits it", () => {
  assert.match(
    slot,
    /const loadedWorkflow = workflowForLoadedModel\(\{\s*current: workflowOfTool\(tool\),\s*audioWorkflows: res\.audio_workflows,\s*music: isMusicGenerationModel\(repoId, res\.audio_type\),\s*\}\);[\s\S]{0,200}?rememberModel\(loadedWorkflow, repoId\);[\s\S]{0,420}?if \(modeRef\.current === "speak" && toolRef\.current === tool\)\s*workspace\.commitWorkflow\(loadedWorkflow\);/,
  );
  assert.match(
    host,
    /if \(modeRef\.current === "speak" && ttsLoaded\) \{\s*const workspace = useAudioWorkspaceStore\.getState\(\);\s*const home = workflowForLoadedModel\(\{\s*current: workspace\.workflow,\s*audioWorkflows: status\.audio_workflows,\s*music: musicGeneration,\s*\}\);\s*workspace\.adoptWorkflow\(home\);/,
  );
  assert.doesNotMatch(host, /adoptWorkflow\("music"\)/);
});

test("?workflow= names the page ahead of ?task=, and both go through the workflow gate", () => {
  assert.match(
    handoff,
    /const urlWorkflow = audioRouteIntent\(routeSearch\);[\s\S]*?const action = audioWorkflowUrlAction\(\{\s*urlWorkflow,/,
  );
  // A successful switch keeps only the page in the URL, so a reload reopens it.
  assert.match(
    handoff,
    /if \(action\.kind === "intent"\) \{[\s\S]{0,120}?if \(!openAddress\(action\.workflow, undefined, asLeft\)\) return;\s*lastSyncedWorkflow\.current = action\.workflow;[\s\S]{0,120}?void navigateSelf\(\{\s*to: "\/audio",\s*search: \{ workflow: action\.workflow \},\s*replace: true,\s*\}\);/,
  );
  // The committed page is written back with replace only, and only while Audio is the route.
  assert.match(
    handoff,
    /useEffect\(\(\) => \{\s*if \(!active\) \{\s*lastSyncedWorkflow\.current = null;\s*pendingWrite\.current = null;\s*return;\s*\}/,
  );
  assert.match(
    handoff,
    /lastSyncedWorkflow\.current = action\.workflow;\s*pendingWrite\.current = \{ from: urlWorkflow \};\s*void navigateSelf\(\{\s*to: "\/audio",\s*search: \(prev\) => \(\{ \.\.\.prev, workflow: action\.workflow \}\),\s*replace: true,\s*\}\);/,
  );
  // A write still in flight is not read back as a request for the page it left.
  assert.match(
    handoff,
    /if \(urlWorkflow === pendingWrite\.current\.from\) return;/,
  );
  assert.doesNotMatch(handoff, /search: \{\}/);
  assert.doesNotMatch(handoff, /replace: false/);
  assert.doesNotMatch(handoff, /commitWorkflow\(/);
  assert.match(
    handoff,
    /search: \(prev\) => \(\{ \.\.\.prev, workflow: clipWorkflow\(clip\) \}\)/,
  );
});

test("Speak and Music keep separate drafts that survive a reload", () => {
  assert.match(generation, /readLastPrompt\(ttsDraftKey\("prompt", "speak"\)\)/);
  assert.match(generation, /readLastPrompt\(ttsDraftKey\("prompt", "music"\)\)/);
  assert.match(generation, /const base = workflow === "music" \? "audio:music" : "audio";/);
  assert.match(generation, /saveLastPrompt\(ttsDraftKey\(field, page\), next\);/);
});

test("Generate says why it is off and runs from Mod+Enter anywhere on the page", () => {
  assert.match(host, /: "Type the text to speak\."/);
  assert.match(host, /\{ reason: "Choose a model first\." \}/);
  assert.match(host, /if \(busy === "generating"\) setGenerationError\(null\);/);
  assert.match(host, /!pageRootRef\.current\?\.contains\(event\.target\)/);
  assert.match(
    host,
    /const handlePageGenerate =\s*job === "design" \? handleDesign :\s*ttsWorkflow === "separate" \? separate\.handleGenerate :\s*ttsWorkflow === "clone" \? clone\.handleGenerate :\s*ttsWorkflow === "edit" \? edit\.handleGenerate :\s*ttsWorkflow === "convert" \? convert\.handleGenerate : handleGenerate;/,
  );
  assert.match(host, /if \(useCreateView\.getState\(\)\.dictating\) return;/);
  assert.match(host, /if \(generateBlocker === null\) void handlePageGenerate\(\);/);
});

test("each page tours its own model and settings", () => {
  assert.match(tour, /buildAudioTourSteps = \(transcribing: boolean\)/);
  assert.match(host, /buildAudioTourSteps\(pageWorkflow === "transcribe"\)/);
});

test("Send to lists Audio pages from the shared workflow list", () => {
  const card = readSrc("features/audio/components/clip-card.tsx");
  // send-targets decides eligibility while the menu preserves page order
  assert.match(card, /AUDIO_WORKFLOWS\.filter\(\(tab\) => handlers\[tab\.id\]\)/);
  assert.match(
    host,
    /if \(!transitionWorkflow\("transcribe"\)\) return;[\s\S]{0,200}?takeTranscribeSource\(reference\(\)\);/,
  );
});

test("an unlisted clip stays on the page that made it", () => {
  assert.equal((generation.match(/saved: (?:true|false),\s*workflow,/g) ?? []).length, 2);
  assert.match(host, /const pageFallbackClip = fallbackClip\?\.workflow === ttsWorkflow \? fallbackClip : null;/);
  assert.match(host, /pageFallbackClip\?\.saved === false && mode === "speak" && !voicesOpen \? \(\s*<UnsavedClip/);
});

test("switching between Speak and Music passes the same busy gate as a mode switch", () => {
  assert.match(
    slot,
    /next !== store\.workflow &&\s*mode === "speak" &&\s*slotForWorkflow\(next\) === "speak"\s*\) \{[^{]*?if \(!canTransitionAudioMode\(busyRef\.current\) && busyRef\.current !== "loading"\) \{[\s\S]{0,200}?return false;/,
  );
});

test("the Max tokens stop warning from main lives in the generation hook", () => {
  assert.match(
    generation,
    /if \(generated\.choices\[0\]\?\.finish_reason === "length"\)\s*toast\.warning\(\s*maxTokens < TTS_MAX_TOKENS/,
  );
});

test("Send to waits for a model on its way, and leaves a clip being made to go on", () => {
  assert.match(
    host,
    /const runBusy = useCallback\(\(\) => \{\s*if \(canTransitionAudioMode\(busyRef\.current\)\) return false;\s*toast\.info\([^)]*\);\s*return true;/,
  );
  // Transcribe must use the same busy guard as every other target
  assert.match(
    host,
    /clipSendTargets\(clip, ttsWorkflow\)\.map\(\(id\) => \[\s*id,\s*\(\) => \{\s*if \(runBusy\(\)\) return;\s*handlers\[id\]\?\.\(\);/,
  );
});

test("switching between Speak and Music disowns a pending pick", () => {
  assert.match(
    slot,
    /return false;\s*\}\s*invalidatePendingTtsSelection\(\);\s*\} else if \(!transitionMode/,
  );
});

test("trained checkpoints are split between Speak and Music like the catalog", () => {
  assert.match(
    host,
    /trainedTtsModels\.filter\(\s*\(model\) =>\s*isMusicGenerationModel\(model\.id, model\.audioType\) ===\s*\(ttsWorkflow === "music"\),\s*\)/,
  );
});
