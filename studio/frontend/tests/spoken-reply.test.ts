// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";

import { spokenReply } from "../src/features/characters/voice.ts";
import { answerTextFromParts, stripSearchImageTokens } from "../src/features/chat/search-images/search-images.ts";
import * as audioPlayerTag from "../src/features/chat/utils/audio-player-tag.ts";
import { markdownToSpeechText } from "../src/features/chat/utils/speech-text.ts";
import * as latex from "../src/lib/latex.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const PLAYER = audioPlayerTag.audioPlayerTag("UklGRg==");
const LEO = { id: "leo", name: "Leo" } as never;

let narration = "all";
let speak: (text: string, model: string) => Promise<string> = async () => "UklGRg==";
const { canSpeakReplyDirectly, readReplyAloud } = loadWithStubs<typeof import("../src/features/chat/voice/spoken-reply.ts")>(
  new URL("../src/features/chat/voice/spoken-reply.ts", import.meta.url),
  {
    "@/lib/latex": latex,
    "@/features/characters/preferences-store": { useCharacterPreferences: { getState: () => ({ narration }) } },
    "@/features/characters/voice": { spokenReply },
    "../adapters/studio-speech-synthesis-adapter": { requestReplySpeech: (text: string, model: string) => speak(text, model) },
    "../search-images/search-images": { answerTextFromParts, stripSearchImageTokens },
    "../utils/audio-player-tag": audioPlayerTag,
    "../utils/speech-text": { markdownToSpeechText },
  },
);

async function read(content: { type: string; text?: string }[], speaker?: never) {
  const said: string[] = [];
  speak = async (text, model) => {
    said.push(`${model}: ${text}`);
    return "UklGRg==";
  };
  const player = await readReplyAloud(content, speaker, "lfm3", new AbortController().signal);
  return { player, said };
}

test("only a turn with no tools, image, video or stop strings asks for a direct spoken reply", () => {
  const turn = { model: "lfm3", messages: [], stream: true, audio_base64: "UklGRg==" } as never as Parameters<
    typeof canSpeakReplyDirectly
  >[0];
  assert.equal(canSpeakReplyDirectly(turn), true);
  assert.equal(canSpeakReplyDirectly({ ...turn, enable_tools: false, stop: [] }), true);
  for (const extra of [{ enable_tools: true }, { stop: ["\nUser:"] }, { image_base64: "x" }, { video_base64: "x" }]) {
    assert.equal(canSpeakReplyDirectly({ ...turn, ...extra }), false, JSON.stringify(extra));
  }
});

test("the reading leaves out reasoning, tool output and code", async () => {
  const { player, said } = await read([
    { type: "reasoning", text: "They want a sum." },
    { type: "tool-call", text: "441070401" },
    { type: "text", text: "The result is **42**.\n\n```py\nprint(42)\n```\n\nAnything else?" },
  ]);
  assert.equal(player, PLAYER);
  assert.deepEqual(said, ["lfm3: The result is 42.\nAnything else?"]);
});

test("a character's reading drops its name and follows the narration setting", async () => {
  narration = "dialogue";
  const { said } = await read([{ type: "text", text: 'Leo: *waves* "Good morning."' }], LEO);
  narration = "all";
  assert.deepEqual(said, ["lfm3: Good morning."]);
});

test("a reply with nothing to say, or a failed reading, leaves the text alone", async () => {
  assert.deepEqual(await read([{ type: "text", text: "```py\nprint(42)\n```" }]), { player: null, said: [] });
  speak = async () => {
    throw new Error("HTTP 500");
  };
  assert.equal(await readReplyAloud([{ type: "text", text: "Hi." }], undefined, "lfm3", new AbortController().signal), null);
});

test("the adapter reads a reply only after the written one is out, and Stop then ends only the reading", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.doesNotMatch(adapter, /activeModel\?\.speaks && turnAudioBase64/);
  const stops = adapter.indexOf("stop: characterRun.stop");
  assert.ok(stops > 0 && stops < adapter.indexOf("canSpeakReplyDirectly(requestPayload)"));
  const written = adapter.indexOf("yield {\n          content: finalContent,");
  const reading = adapter.indexOf("await readReplyAloud(");
  assert.ok(written > 0 && written < reading);
  assert.match(adapter.slice(written, reading), /runSignal\.removeEventListener\("abort", onAbortCancel\);/);
});

test("the written reply is saved before the reading starts, and the player is added after", async () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const start = adapter.indexOf("if (replyReader && !runSignal.aborted) {");
  const body = adapter.slice(start, adapter.indexOf("\n      } catch (err) {", start));
  const steps: string[] = [];
  const later = (step: string) => async () => {
    await new Promise((resolve) => setTimeout(resolve, 5));
    steps.push(step);
    return PLAYER;
  };
  const deps = {
    replyReader: "lfm3",
    resolvedThreadId: "chat",
    finalContent: [{ type: "text", text: "Hi." }],
    runSignal: new AbortController().signal,
    onAbortCancel: () => {},
    ThreadAutosaveHandle: { saveReply: (id: string) => later(`saved ${id}`)() },
    runtime: { setToolStatus: () => {} },
    liveThreadKey: () => "chat",
    serverCancel: () => {},
    translate: (key: string) => key,
    characterTurn: undefined,
    readReplyAloud: later("read"),
  };
  const js = ts.transpile(`return (async function* () { ${body} })()`, { target: ts.ScriptTarget.ES2022 });
  for await (const update of new Function(...Object.keys(deps), js)(...Object.values(deps))) {
    steps.push(update.content.at(-1).text);
  }
  assert.deepEqual(steps, ["saved chat", "read", PLAYER]);
  assert.match(
    readSrc("features/chat/runtime-provider.tsx"),
    /registerReplySave\(\(threadId\) =>\s*isRunActiveRef\.current\(threadId\)\s*\? queueSaveRef\.current\(threadId, true\)/,
  );
});
