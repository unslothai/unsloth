// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";

import {
  AUDIO_CPP_REPO,
  audioCppModelFor,
  speaksInCopiedVoices,
} from "../src/features/audio/audio-cpp-catalog.ts";
import {
  DESIGN_LINE,
  JOB_WORKFLOW,
  fitsJob,
  isDesigned,
  isJob,
  jobOfModel,
  nameFitsJob,
  nameSings,
  toolOf,
} from "../src/features/audio/simple/jobs.ts";
import { leadRows } from "../src/features/model-picker/components/model-selector/recommended-fit.ts";
import { readSrc } from "./helpers/kit.ts";

const read = (path: string) => readSrc(`features/audio/${path}`);
const host = read("audio-page.tsx");
const tools = read("simple/tools.ts");
const starters = read("records/starter-models.ts");

const clip = (workflow: string, rest: object = {}, prompt = "") => ({
  audio: { workflow, role: null, mode: null, style: null, ...rest },
  media: { prompt },
});

test("a clip is listed under the tool that made it", () => {
  assert.equal(toolOf(clip("speak")), "speak");
  assert.equal(toolOf(clip("music", { mode: "song" })), "music");
  assert.equal(toolOf(clip("music", { mode: "sfx" })), "sounds");
  assert.equal(toolOf(clip("separate", { role: "vocals" })), "separate");
  assert.equal(toolOf(clip("separate", { role: "voice" })), "clean");
  assert.equal(toolOf(clip("separate", { role: "restored" })), "clean");
  assert.equal(toolOf({ audio: null }), null);
});

test("only a voice made from a description counts as one", () => {
  const made = clip("speak", { style: "An old sailor" }, DESIGN_LINE);
  assert.ok(isDesigned(made));
  assert.equal(toolOf(made), "design");
  assert.equal(toolOf(clip("speak", { style: "An old sailor" }, "Hello")), "speak");
  assert.equal(toolOf(clip("speak", {}, DESIGN_LINE)), "speak");
});

test("a model fits the very job, not only the page it belongs to", () => {
  const music = (...ids: string[]) => ({
    active_model: "x",
    audio_music: { modes: ids.map((id) => ({ id })) },
  });
  assert.ok(fitsJob(music("song"), "music", null));
  assert.ok(!fitsJob(music("song"), "music", "sounds"));
  assert.ok(fitsJob(music("sfx"), "music", "sounds"));
  assert.ok(!fitsJob(music("sfx"), "music", null));
  assert.ok(fitsJob(music("song", "sfx"), "music", "sounds"));
  assert.ok(fitsJob({ active_model: "x" }, "music", null));
  assert.ok(!fitsJob({ active_model: "x" }, "music", "sounds"));

  const splits = (goal: string) => ({ active_model: "x", audio_separation: { goal } });
  assert.ok(fitsJob(splits("stems"), "separate", null));
  assert.ok(!fitsJob(splits("stems"), "separate", "clean"));
  assert.ok(fitsJob(splits("voice"), "separate", "clean"));
  assert.ok(fitsJob(splits("restore"), "separate", "clean"));

  const speaks = (active_model: string, needs: string[] = []) => ({
    active_model,
    audio_required_inputs: needs,
  });
  assert.ok(fitsJob(speaks("PocketTTS-GGUF"), "speak", null));
  assert.ok(!fitsJob(speaks("PocketTTS-GGUF"), "speak", "design"));
  assert.ok(fitsJob(speaks("VoxCPM2-GGUF"), "speak", null));
  assert.ok(fitsJob(speaks("VoxCPM2-GGUF"), "speak", "design"));
  assert.ok(fitsJob(speaks("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"), "speak", "design"));
  assert.ok(!fitsJob(speaks("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"), "speak", null));
  assert.ok(!fitsJob(speaks("Maya1-GGUF", ["instruct"]), "speak", null));
  assert.ok(!fitsJob(null, "speak", null));
});

const starterIds = (part: string) =>
  [...part.matchAll(/starter\(\s*(?:"([^"]+)"|VOICE_ISOLATOR)/g)].map(([, id]) =>
    id
      ? `${AUDIO_CPP_REPO}/${id}`
      : (/const VOICE_ISOLATOR = "([^"]+)"/.exec(starters)?.[1] ?? ""),
  );

test("every suggested model exists", () => {
  const ids = starterIds(starters);
  assert.ok(ids.length > 24, String(ids.length));
  for (const id of ids) {
    const known = audioCppModelFor(id);
    assert.ok(known, `${id} is not in the catalogue`);
  }
});

test("the models suggested for a job can do it by their name", () => {
  const jobs = starters.slice(starters.indexOf("export const JOB_STARTERS"));
  for (const job of Object.keys(JOB_WORKFLOW)) {
    assert.ok(isJob(job));
    const from = jobs.indexOf(`  ${job}: [`);
    const ids = starterIds(jobs.slice(from, jobs.indexOf("\n  ],", from)));
    assert.ok(ids.length > 1, job);
    for (const id of ids)
      assert.ok(
        nameFitsJob(id, JOB_WORKFLOW[job], job, audioCppModelFor(id)?.goal ?? null),
        `${id} for ${job}`,
      );
  }
});

test("no sound is drawn as a disc", () => {
  for (const file of readdirSync(new URL("../src/features/audio/simple/", import.meta.url)))
    assert.doesNotMatch(
      read(`simple/${file}`),
      /RecordDisc|TapeReel|CuttingRecord|record-disc|record-tile/,
      file,
    );
});

test("its tools are on the left, like those of Images and Video", () => {
  assert.match(host, /useToolRailPane\(\)/);
  assert.match(host, /<ToolRail \{\.\.\.tools\} docked=\{false\} dataTour="audio-mode" \/>/);
  assert.match(host, /tools=\{<ToolBar \{\.\.\.tools\} dataTour="audio-mode" \/>\}/);
});

test("every tool has a word for its one button", () => {
  const verbs = tools.slice(tools.indexOf("export const VERBS"));
  for (const id of [
    "speak",
    "clone",
    "design",
    "edit",
    "convert",
    "music",
    "sounds",
    "separate",
    "clean",
    "transcribe",
  ]) {
    assert.match(verbs, new RegExp(`\\b${id}: "`), id);
  }
});

test("nothing is downloaded without asking, and what is here opens by itself once", () => {
  assert.match(host, /const opensItself =\s*choosingModel && !modelThere && easyHere &&/);
  assert.match(host, /if \(!opensItself \|\| tried\) return;\s*setTried\(true\);/);
  assert.match(host, /if \(sttHere && busy === null\) return handleTranscribe\(\);\s*setTried\(false\);\s*setAsk\("transcribe", "run"\);/);
});

test("a hidden text is never spoken from the Voices page", () => {
  assert.match(host, /const press = \(\) => \{\s*if \(voicesOpen \|\|[^)]*\) return;/);
});

test("a model that does one job only opens that job's page", () => {
  assert.equal(jobOfModel("Stable-Audio-3-Small-SFX-GGUF", "music"), "sounds");
  assert.equal(jobOfModel("Stable-Audio-3-Medium-GGUF", "music"), null);
  assert.equal(jobOfModel("x", "separate", "voice"), "clean");
  assert.equal(jobOfModel("x", "separate", "stems"), null);
  assert.equal(jobOfModel("Qwen3-TTS-VoiceDesign", "speak"), "design");
  assert.equal(jobOfModel("PocketTTS-GGUF", "speak"), null);
});

test("a model's name says what it can do before it is open", () => {
  const id = (name: string) => `${AUDIO_CPP_REPO}/${name}`;
  // Speaks without being told who is talking, so Create lists it.
  assert.ok(nameFitsJob(id("Irodori-TTS-600M-v3-VoiceDesign-GGUF"), "speak", null));
  assert.ok(!nameFitsJob(id("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"), "speak", null));
  assert.ok(!nameSings(id("MiDashengLM-Gen-GGUF")));
  assert.ok(nameSings(id("ACE-Step1.5-GGUF")));
  assert.ok(speaksInCopiedVoices(id("KugelAudio-0-Open-GGUF")));
});

test("a reload stays on the job it was left on", () => {
  assert.match(
    host,
    /const openAddress = useCallback\([\s\S]{0,260}?kept && JOB_WORKFLOW\[kept\] === next\s*\? kept/,
  );
});

test("Back finds the Voices page again, and a clip from the Library is not behind it or a story", () => {
  assert.match(host, /const voices = asLeft && !model && next === "speak" && useVoicesPage\.getState\(\)\.open;[\s\S]{0,120}?if \(voices\) showVoices\(\);/);
  assert.match(host, /onItemOpened: useCallback\([\s\S]{0,80}?setStoryOpen\(null\);\s*showVoices\(false\);\s*setViewing\(/);
  assert.match(host, /if \(next !== "speak"\) setStoryOpen\(null\);/);
  assert.match(host, /if \(viewing\) setStoryOpen\(null\);/);
});

test("a document that took a while to read goes to Create, whatever is open by then", () => {
  assert.match(
    host,
    /await readStoryFile\(file\);[\s\S]{0,200}?setPrompt\(text, "speak"\);\s*if \(toolRef\.current === "speak"\) setStoryOpen\("story"\);/,
  );
});

test("a listening model on its way says so, and is noticed when it is here", () => {
  assert.match(host, /useSttArriving\(\(\) => void refreshSttStatus\(\)\)/);
  assert.match(read("simple/tool-boxes.tsx"), /Getting a model that listens/);
});

test("the box has the app's own model picker beside its button, in every tool", () => {
  assert.match(host, /picker: modelSelector,/);
  assert.match(read("simple/box.tsx"), /\{picker\}[\s\S]{0,900}?\{run\.verb\}/);
  assert.match(read("simple/voices.tsx"), /\{picker\}/);
  assert.match(host, /onValueChange=\{pickSimple\}/);
});

test("a picked model is kept for its tool and opened before any suggestion", () => {
  assert.match(read("hooks/use-audio-model-slot.ts"), /setModel\(workflowOfTool\(tool\) === loadedWorkflow \? tool : loadedWorkflow, \{\s*id: repoId,/);
  assert.match(host, /keptModel && suits\(keptModel\.id\)\s*\? keptModel\.id/);
  assert.match(read("stores/simple-mode.ts"), /partialize: [^\n]*models/);
});

test("the models that copy voices are the ones the catalogue says do", () => {
  const id = (name: string) => `${AUDIO_CPP_REPO}/${name}`;
  assert.ok(speaksInCopiedVoices(id("PocketTTS-GGUF")));
  assert.ok(speaksInCopiedVoices(id("VoxCPM2-GGUF")));
  assert.ok(!speaksInCopiedVoices(id("Kokoro-82M-GGUF")));
  assert.ok(!speaksInCopiedVoices(id("Chatterbox-GGUF")));
});

test("what waits for a model never starts with another one", () => {
  const slot = read("hooks/use-audio-model-slot.ts");
  assert.match(slot, /setBusy\("loading"\);[^;]*?setTtsNext\(null\);/);
  assert.match(host, /if \(openFailure\) return;[\s\S]{0,160}?if \(voiceToUse && toolKey === "speak"\) return;/);
  assert.match(host, /if \(wasReadied\.current\.has\(toolKey\)\) void handlePageGenerate\(\);/);
});

test("the last choice of a voice or a connection is the one that speaks", () => {
  assert.equal(host.match(/setSpeakConnectionId\(null\);[^}]{0,120}?setVoiceToUse\(/g)?.length, 2);
  assert.match(host, /setVoiceToUse\(null\);\s*setSpeakConnectionId\(id\);/);
});

test("a page's own suggestions lead the shared model list", () => {
  const rows = ["a", "Repo/B", "c", "d"].map((id) => ({ id }));
  const ids = (lead?: string[]) => leadRows(lead, rows).map(({ id }) => id);
  assert.deepEqual(ids(["d", "repo/b", "missing"]), ["d", "Repo/B", "a", "c"]);
  assert.deepEqual(ids(), ["a", "Repo/B", "c", "d"]);
});

test("the bottom of the box is one row, and nothing is written for you", () => {
  const box = read("simple/box.tsx");
  const row = box.slice(box.lastIndexOf("<div", box.indexOf("{left}")), box.indexOf('id="simple-why"'));
  assert.match(row, /^<div className="flex min-w-0 items-center gap-1\.5[ "]/);
  assert.doesNotMatch(row, /flex-wrap|basis-full/);
  assert.match(row, /<RunArrow\s*label=\{run\.verb\}/);
});

test("long words fade where they are cut, and nothing glows", () => {
  const box = read("simple/box.tsx");
  assert.match(box, /const fade = useEdgeFade\(box, value\);/);
  assert.doesNotMatch(`${box}${read("simple/simple.css")}${read("story/story-stage.tsx")}`, /glow/);
  assert.doesNotMatch(read("simple/simple-page.tsx"), /mask-image/);
  for (const file of ["simple/source-box.tsx", "pages/transcribe-page.tsx"])
    assert.match(read(file), /<AddHere/, file);
});

test("run settings and the filter are in the header of every tool", () => {
  const header = host.slice(host.indexOf("<CreateHeader"), host.indexOf("</CreateHeader>"));
  assert.match(header, /menu=\{[^}]*\(className\) => <SimpleFilterMenu tool=\{pageTool\}/s);
  assert.equal(host.match(/\{settingsPanel\}/g)?.length, 1);
});

test("no two tools look alike in the menu", () => {
  const menu = tools.slice(tools.indexOf("SIMPLE_TOOLS"), tools.indexOf("interface Side"));
  const icons = [...menu.matchAll(/icon: (\w+)/g)].map(([, icon]) => icon);
  assert.equal(icons.length, 7);
  assert.equal(new Set(icons).size, icons.length);
  assert.match(tools, /id: "speak", label: "Create"/);
  assert.deepEqual(icons.filter((icon) => /Wave|Voice|Speech|Lines/.test(icon)), ["AiSpeechIcon"]);
});

test("two pairs of tools share a place in the menu, a switch and a list", () => {
  assert.match(tools, /music: \[\s*\{ id: "music", label: "Music".*\s*\{ id: "sounds", label: "Sound"/);
  assert.match(tools, /separate: \[\s*\{ id: "clean", label: "Remove noise".*\s*\{ id: "separate", label: "Split into parts"/);
  assert.match(tools, /sounds: "music",\s*clean: "separate",/);
  assert.match(host, /useSimpleMode\.getState\(\)\.sides\[id\] \?\?/);
  assert.match(host, /now === "sfx" && !sfx\.prompt\.trim\(\)/);
  assert.equal(host.match(/\{(!changingSong && )?sideSwitch\}/g)?.length, 2);
  assert.match(host, /<SideSwitch tool=\{toolKey\} over=\{true\}/);
  const page = read("simple/simple-page.tsx");
  assert.match(page, /listOf\(by\) === listOf\(tool\)/);
  assert.match(page, /key=\{changing \? "change" : place\}/, "the switch stays put while it is used");
  assert.match(read("simple/clip-list.tsx"), /iconOf\(tool\)/);
});

test("search is in the header, as on Images and Video", () => {
  assert.match(host, /searchName=\{SEARCHES\[pageTool\]\}/);
  for (const file of ["simple/clip-list.tsx", "simple/transcript-list.tsx"])
    assert.doesNotMatch(read(file), /type="search"|SearchField/, file);
  for (const file of ["simple/clip-list.tsx", "simple/voices.tsx", "transcript-gallery.tsx"])
    assert.match(read(file), /useCreateView\(\(state\) => state\.query\)/, file);
});

test("soundwaves are grey, and every row ends in its menu", () => {
  assert.doesNotMatch(read("simple/wave.tsx"), /\bcolor\b/);
  for (const file of ["simple/clip-list.tsx", "simple/examples.tsx", "simple/transcript-list.tsx"])
    assert.match(read(file), /<RowEnd/, file);
  assert.match(read("simple/examples.tsx"), /icon=\{MoreHorizontalIcon\} label=\{`More for \$\{title\}`\}/);
});

test("simple icons are one choice, in Audio and in the Library", () => {
  assert.match(read("simple/look.tsx"), /useLibrarySettingsStore\(\(state\) => state\.plainAudioArt\)/);
  assert.equal(read("simple/filter.tsx").match(/toggles=\{\[plain\]\}/g)?.length, 2);
  assert.match(readSrc("features/library/components/library-toolbar.tsx"), /set\(\{ plainAudioArt: checked === true \}\)/);
});

test("only the list in a dropdown scrolls, so its corners stay round", () => {
  assert.match(read("simple/look.tsx"), /export const POPUP = "[^"]*overflow-hidden!/);
  for (const file of ["simple/box.tsx", "simple/source-box.tsx", "story/story-cast.tsx"])
    assert.match(read(file), /cn\(\s*POPUP,/, file);
  assert.match(
    readSrc("features/model-picker/components/model-selector.tsx"),
    /"overflow-hidden pt-4 pb-0 pl-4"/,
  );
});

test("every composer has the same row: + first, the microphone beside the arrow", () => {
  const box = read("simple/box.tsx");
  assert.ok(box.indexOf("{left}") < box.indexOf("{picker}"));
  assert.ok(box.indexOf("{picker}") < box.indexOf("!run.making && mic"));
  assert.ok(box.indexOf("!run.making && mic") < box.indexOf("<RunArrow"));
  assert.equal(host.match(/<AddButton/g)?.length, 3);
  assert.match(host, /slot\.handle\.current\?\.browse\(\)/);
  assert.match(host, /slot\.handle\.current\?\.pick\(next\)/);
  for (const file of ["pages/transcribe-page.tsx", "story/story-stage.tsx"])
    assert.match(read(file), /<AddButton/, file);
  for (const file of ["simple/tool-boxes.tsx", "simple/song-change.tsx"]) {
    const uses = read(file).split("<SourceBox").slice(1);
    assert.ok(uses.length > 0 && uses.every((use) => /^\s*inRow=\{true\}/.test(use)), file);
  }
});

test("the settings of a model show before it is open, and are kept where it reads them", () => {
  const ahead = read("components/settings-ahead.tsx");
  assert.match(host, /\{!modelFits \? \(\s*<SettingsAhead\s*key=\{aheadModel\}\s*model=\{aheadModel\}/);
  assert.match(ahead, /readAudioOptionValues\(model\)/);
  assert.match(ahead, /saveAudioOptionValues\(model, next\)/);
  assert.match(ahead, /setToolValue\(toolValueKey\(model, workflow, id\), value\)/);
  assert.match(read("pages/transcribe-page.tsx"), /\{hasModel \? \([\s\S]{0,300}\) : \(\s*<TranscribeAhead/);
});

test("the API button shares its line with the settings button", () => {
  const layout = readSrc("features/create/create-layout.tsx");
  assert.match(layout, /icon=\{ApiIcon\}[\s\S]{0,160}className=\{HEADER_CIRCLE\}/);
});

test("a popup's list draws its own bar, in the popup's padding, in every browser", () => {
  const list = read("simple/popup-list.tsx");
  assert.match(read("simple/look.tsx"), /export const POPUP = "[^"]*rounded-\[24px\] p-2\.5"/);
  assert.match(list, /cn\("-mr-2\.5 flex/);
  assert.match(list, /between && "first:-mt-2 not-first:-mt-0\.5 last:-mb-2 not-last:-mb-0\.5"/);
  assert.doesNotMatch(list, /gradient|mask/i);
  assert.match(list, /orientation="vertical"\s*className="group\/bar flex w-2\.5 /);
  for (const file of [
    "components/voice-list.tsx",
    "simple/source-box.tsx",
    "story/story-cast.tsx",
    "story/story-sheet.tsx",
    "story/story-stage.tsx",
  ]) {
    const source = read(file);
    assert.match(source, /<PopupList/, file);
    assert.match(source, /onKeyDown=\{popupKeys\}/, file);
  }
});

test("a voice is heard from its picture, and picking one closes the list", () => {
  assert.match(read("simple/voice-option.tsx"), /<PlayMark playing=\{playing\} className=\{playing \|\| waiting \? undefined : ON_ROW\} \/>/);
  assert.match(read("components/voice-list.tsx"), /onPick\(voice\);\s*close\(\);/);
});

test("an edge fades by as much as is hidden behind it", () => {
  assert.match(read("simple/use-edge-fade.ts"), /Math\.min\(Math\.round\(px\), most\)/);
});

test("your own clips wear the Library's icon", () => {
  assert.match(read("simple/source-box.tsx"), /voiceFirst \? UserMultipleIcon : LibrariesIcon/);
});

test("the header's icons, not their buttons, reach the page's edge, and stay put with the panel open", () => {
  const layout = readSrc("features/create/create-layout.tsx");
  assert.match(layout, /const HEADER_RIGHT =\s*"max\(4px, var\(--create-edge\) - 10px \* var\(--ui-space-scale, 1\)\)/);
  assert.equal(layout.match(/paddingRight: `calc\(\$\{HEADER_RIGHT\}\)`/g)?.length, 2);
});

test("the tools beside a page stand in the middle of its height", () => {
  const tools = readSrc("features/create/create-tools.tsx");
  assert.match(tools, /top-\(--create-top\) z-30 hidden items-center py-2 /);
});

test("a model that would not open holds up its own tool only", () => {
  assert.match(host, /const openFailure =\s*anyFailure && \(anyFailure\.tool \?\? toolKey\) === toolKey \? anyFailure : null;/);
  assert.match(host, /const looksForOne =\s*choosingModel && !modelThere && gettingHere === null &&[\s\S]{0,90}?openFailure === null &&/);
  assert.match(host, /const ahead = mode === "transcribe" \? 0 : queued\.length;/);
  assert.match(host, /const clipFirst = busy === "generating" \|\| ahead > 0;/);
});

test("a dark button stays dark under the pointer", () => {
  assert.match(read("simple/look.tsx"), /export const STRONG = cn\(\s*SOFT,\s*"bg-foreground text-background hover:bg-foreground /);
});

test("a deleted voice request keeps whom it is for", () => {
  const cast = readSrc("features/audio/story/story-cast.tsx");
  assert.match(cast, /act: \(\) => onAdd\(one\)/);
});

test("small waves come from the server's outline, not from the whole file", () => {
  assert.match(readSrc("features/audio/simple/item-wave.tsx"), /useItemOutline\(seen \? item : null\)/);
  assert.match(
    readSrc("features/audio/records/record-sound.ts"),
    /const loadItemOutline = [\s\S]{0,260}?fetchLibraryPeaks\(item\)[\s\S]{0,200}?catch \{\s*return readItemSound\(item\);/,
  );
});
