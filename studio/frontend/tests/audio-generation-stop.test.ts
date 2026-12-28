// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readAudioWorkspaceSource } from "./helpers/audio-workspace.ts";
import { readSrc } from "./helpers/kit.ts";

const source = readAudioWorkspaceSource();

const { audioGenerationPresentation } = await import(
  "../src/features/audio/audio-page-policy.ts"
);

test("a run that reloads the model first can be stopped while it switches", () => {
  assert.deepEqual(audioGenerationPresentation("switching"), {
    status: "Switching model…",
    actionLabel: "Stop",
    canStop: true,
  });
  assert.deepEqual(
    audioGenerationPresentation("switching", "Switching Chatterbox to talking…"),
    {
      status: "Switching Chatterbox to talking…",
      actionLabel: "Stop",
      canStop: true,
    },
  );
  assert.equal(
    audioGenerationPresentation("generating", "Switching…")?.status,
    "Generating audio…",
  );
});

test("generation exposes Stop only while the request controller can abort", () => {
  assert.match(
    source,
    /const handleStopGeneration[\s\S]*const controller = generateAbort\.current;[\s\S]*!controller \|\| controller\.signal\.aborted[\s\S]*updateGenerationPhase\("stopping"\);[\s\S]*controller\.abort\(\)/,
  );
  assert.match(source, /onStop: stopMaking,/);
  assert.match(
    readSrc("features/audio/simple/clip-list.tsx"),
    /\{one\.onStop &&[\s\S]{0,500}?onClick=\{one\.onStop\} className=\{SOFT\}/,
  );
});

test("generation progress follows the request-owned lifecycle", () => {
  const run = readSrc("features/audio/hooks/use-generation-run.ts");
  assert.match(
    run,
    /generateAbort\.current = controller;\s*updateGenerationPhase\(job\.phase \?\? "generating"\);\s*try \{\s*await job\.run\(/,
  );
  assert.match(
    readSrc("features/audio/hooks/use-speech-generation.ts"),
    /const generated = await generateAudio[\s\S]*?\);\s*if \(last\) finishing\(\);\s*const refreshed = await refreshGallery/,
  );
  assert.match(
    run,
    /catch \(error\) \{\s*if \(!controller\.signal\.aborted\) \{\s*updateGenerationPhase\("finishing"\);[\s\S]*await refreshStatus\(\)/,
  );
  assert.match(
    run,
    /const release = \(\) => \{\s*updateGenerationPhase\(null\);\s*busyRef\.current = null;\s*setBusy\(null\);\s*\};/,
  );
  assert.match(
    run,
    /finally \{\s*generateAbort\.current = null;\s*job\.onEnd\?\.\(\);\s*release\(\);/,
  );
});

test("opening another tool leaves the clip being made alone", () => {
  const slot = readSrc("features/audio/hooks/use-audio-model-slot.ts");
  assert.match(slot, /if \(!canTransitionAudioMode\(busyRef\.current\)\)/);
  assert.doesNotMatch(slot, /handleStopGeneration/);
});

test("leaving the audio page does NOT abort an in-flight generation", () => {
  // RootLayout keeps this page mounted so synthesis survives tab switches; only unmount aborts.
  assert.doesNotMatch(
    source,
    /if \(!active\) generateAbort\.current\?\.abort\(\)/,
  );
  assert.match(
    source,
    /useEffect\(\(\) => \(\) => generateAbort\.current\?\.abort\(\), \[generateAbort\]\)/,
  );
});

test("transcription survives page deactivation and aborts on unmount", () => {
  assert.match(
    source,
    /const transcriptionAbort = useRef<AbortController \| null>\(null\)/,
  );
  assert.match(
    source,
    /transcribeSourceWithProgress\(\s*sourceRefOf\(source\),\s*source\.name,\s*\{[\s\S]*signal: controller\.signal/,
  );
  assert.match(
    source,
    /useEffect\(\(\) => \(\) => transcriptionAbort\.current\?\.abort\(\), \[\]\)/,
  );
  assert.doesNotMatch(
    source,
    /if \(controller\.signal\.aborted \|\| !activeRef\.current\) return/,
  );
});

test("a non-abort generation failure refreshes authoritative residency", () => {
  assert.match(
    source,
    /catch \(error\) \{[\s\S]*if \(!controller\.signal\.aborted\)[\s\S]*await refreshStatus\(\)/,
  );
  assert.match(
    source,
    /const refreshStatus[\s\S]*catch \{[\s\S]*setStatus\(null\)/,
  );
});

test("a saved clip the refresh missed keeps its response audio mounted", () => {
  assert.match(
    source,
    /const selectClip = useCallback\(\s*\(id: string, keepFallback = false\) => \{[\s\S]*if \(!keepFallback && !otherPage\) setFallbackClip\(null\);/,
  );
  assert.match(source, /saved: true,\s*workflow,\s*\}\);\s*selectClip\(generated\.clip_id, true\);/);
});

test("the response fallback is dropped once its gallery record arrives", () => {
  assert.match(
    source,
    /fallbackClipRef\.current\?\.saved &&\s*audio\.some\(\(\{ id \}\) => id === galleryCache\.selectedId\)\s*\)\s*setFallbackClip\(null\);/,
  );
});
