// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const page = readSrc("features/audio/pages/transcribe-page.tsx");
const options = readSrc("features/audio/transcript/transcribe-options.tsx");
const words = readSrc("features/audio/transcript/transcript-words.tsx");
const sound = readSrc("features/audio/transcript/use-source-sound.ts");
const live = readSrc("features/audio/transcript/use-live-transcript.ts");
const host = readSrc("features/audio/audio-page.tsx");
const api = readSrc("features/audio/transcribe-api.ts");
const hook = readSrc("features/audio/hooks/use-transcription.ts");
const start = readSrc("features/audio/simple/transcribe.tsx");
const view = readSrc("features/audio/simple/transcript-details.tsx");
const gallery = readSrc("features/audio/transcript-gallery.tsx");
const exporter = readSrc("features/audio/transcript-export.ts");

test("a file, a recording and live listening are three choices, and none starts over a running task", () => {
  assert.match(page, /disabled=\{locked\}\s*onClick=\{browse\}/);
  assert.match(page, /disabled=\{talking \? live\.phase !== "on" : locked\}\s*onStart=\{transcription\.record\}/);
  assert.match(page, /disabled=\{locked\}\s*onClick=\{listen\}[\s\S]{0,260}?Listen live/);
  assert.match(page, /const locked = \(busy !== null && busy !== "generating"\) \|\| live\.phase !== "off";/);
  assert.match(page, /if \(locked \|\| !confirmTranscriptReplacement\(\)\) return;\s*stopSourceSound\(source\);\s*startOver\(\);\s*void pickFile\(file\);/);
});

test("options come from the model's capabilities; what it cannot do is left out", () => {
  assert.match(host, /transcribeSwitches\(\s*transcribeCaps\.caps,/);
  assert.match(options, /if \(value\.disabled && !value\.always\) return null;/);
  assert.match(options, /\{switches\.request\.takesWords && \(\s*<Line\s*label="Names and unusual words"/);
  assert.match(options, /\{!switches\.accent\.disabled && \(\s*<Line\s*label="Accent"/);
  assert.match(options, /transcribeLanguageFor\(language, languages\) \|\| AUTO/);
  assert.match(page, /switches\.translate && transcriptDetails\.source/);
  assert.match(hook, /vocabulary: takesWords \? wordsToHear\(\) : "",/);
});

test("the page says why it cannot write yet, Stop ends a run, Mod+Enter starts one", () => {
  assert.match(page, /ready: ready && !locked && stage !== "uploading",\s*why: blocker\?\.reason \?\? null,/);
  assert.match(page, /transcription\.transcriptionAbort\.current\?\.abort\(\);/);
  assert.match(
    host,
    /generateShortcut\.current = \(\) => \{[\s\S]{0,260}?else if \(canTranscribe\) handleTranscribe\(\);/,
  );
  assert.match(
    host,
    /document\.getElementById\("transcribe-result"\)\?\.focus\(\)/,
  );
  assert.match(view, /id="transcribe-result"/);
});

test("runs send the source by id and the language the page shows; a 404 upload marks it expired", () => {
  assert.doesNotMatch(api, /\bpath:|"path"|audio_path|FormData|body: blob/);
  assert.match(hook, /transcribeSourceWithProgress\(\s*sourceRefOf\(source\),/);
  assert.match(
    api,
    /throw new AudioApiError\(await readFastApiError\(response\), response\.status\)/,
  );
  assert.match(
    hook,
    /error\.status === 404 &&\s*source\.kind === "input"\s*\)\s*\{\s*clearTranscript\(\);\s*onSourceExpired\?\.\(\);/,
  );
  assert.match(
    host,
    /setExpiredTranscribeSourceId\(source\.id\);\s*transcribeSourceHandle\.current\?\.markExpired\(\);/,
  );
  assert.match(host, /\{ language: transcribeLanguage, \.\.\.request \}/);
});

test("a word plays from its time, nothing autoplays, and the list waits for a scrolling reader", () => {
  assert.match(words, /else if \(canPlay && timing !== "none"\) \{\s*touched\.current = 0;\s*onJump\(words\[index\]\.start\);/);
  assert.match(words, /Date\.now\(\) - touched\.current < HANDS_OFF_MS\s*\)\s*return;/);
  assert.match(words, /prefersReducedMotion\(\) \? "auto" : "smooth"/);
  assert.match(sound, /return \(\) => controller\.abort\(\);/);
  assert.doesNotMatch(view + page + words, /autoPlay|\.play\(/);
});

test("the sound outlives the page, but not its recording, and never plays into the microphone", () => {
  const hookBody = sound.slice(sound.indexOf("export function useSourceSound"));
  assert.doesNotMatch(hookBody, /stopLibraryAudio|stopSourceSound/);
  assert.match(sound, /getPlayback\(\)\.track\?\.id === trackIdOf\(source\)\)\s*stopLibraryAudio\(\);/);
  assert.match(page, /const throwAway = \(\) => \{\s*stopSourceSound\(source\);\s*letGo\(\);/);
  assert.match(page, /stopSourceSound\(transcriptRecord\.source\);\s*clearTranscript\(\);/);
  assert.match(live, /if \(run\.current\) return;[^}]*?stopLibraryAudio\(\);\s*const abort/);
});

test("fixed words are saved in order, and a failed save puts the old ones back", () => {
  assert.match(hook, /saving\.current = saving\.current\.then\(\(\) =>\s*saveTranscriptContent\(id, next\)/);
  assert.match(hook, /toastFailure\("Could not save the change", error\);\s*if \(transcriptVersion\.current !== version\) return;\s*show\(before\);/);
  assert.match(hook, /if \(timesPending \|\| next === before\) return;/);
});

test("live listening keeps the whole recording, and keeps the heard words when the last pass fails", () => {
  assert.match(live, /if \(fallsBehind\(session\.runs\)\) giveUp\(MESSAGE\.slow\);/);
  assert.match(live, /callbacks\.current\.onRecorded\(source, session\.text, name\);/);
  assert.match(hook, /setHeardLive\(""\);\s*if \(done\) return;\s*keepHeard\(\);/);
  assert.match(live, /if \(!activeRef\.current && run\.current\) void stop\(\);/);
});

test("both export menus share the timestamp gate, and a download marks only the transcript it saved", () => {
  assert.equal(view.match(/<TranscriptExportItems/g)?.length, 1);
  assert.equal(gallery.match(/<TranscriptExportItems/g)?.length, 1);
  assert.match(
    hook,
    /const version = transcriptVersion\.current;[\s\S]*?let names = speakerNames;[\s\S]*?await downloadTranscript\(format,[\s\S]*?names,[\s\S]*?transcriptVersion\.current === version\s*\)\s*setTranscriptExported\(true\);/,
  );
  assert.match(
    gallery,
    /full = await getTranscript\(record\.id\);[\s\S]*?await downloadTranscript\(format, transcriptExportFromRecord\(full\)\);/,
  );
  assert.match(
    exporter,
    /details: detailsFrom\(record\),\s*names: record\.speaker_names \?\? \{\},/,
  );
  assert.doesNotMatch(gallery, /downloadFile|record\.text, record\.title/);
});
