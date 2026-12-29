// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";

import * as citationUtils from "../src/components/assistant-ui/citation-utils.ts";
import { spokenReply } from "../src/features/characters/voice.ts";
import { answerTextFromParts, stripSearchImageTokens } from "../src/features/chat/search-images/search-images.ts";
import * as audioPlayerTag from "../src/features/chat/utils/audio-player-tag.ts";
import { markdownToSpeechText } from "../src/features/chat/utils/speech-text.ts";
import {
  VOICE_CHAT_MODEL_VOICE,
  VOICE_DEFAULT_TTS_MODEL,
  wantsSpokenReply,
} from "../src/features/chat/voice/voice-models.ts";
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
    "@/components/assistant-ui/citation-utils": citationUtils,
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

test("where chat hears clips, only a turn with one clip and no tools, image, video or stop strings is spoken directly", () => {
  const turn = { model: "lfm3", messages: [], stream: true, audio_base64: "UklGRg==" } as never as Parameters<
    typeof canSpeakReplyDirectly
  >[0];
  assert.equal(canSpeakReplyDirectly(turn, true), true);
  assert.equal(canSpeakReplyDirectly({ ...turn, enable_tools: false, stop: [] }, true), true);
  for (const extra of [
    { enable_tools: true },
    { stop: ["\nUser:"] },
    { extra_audio_base64: ["x"] },
    { image_base64: "x" },
    { video_base64: "x" },
  ]) {
    assert.equal(canSpeakReplyDirectly({ ...turn, ...extra }, true), false, JSON.stringify(extra));
  }
});

test("where chat cannot hear clips (Transformers), tools and stop strings do not turn a question into a transcription", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const start = adapter.indexOf('const voiceModeOn = voiceShapesRun(sideChat);');
  const body = adapter.slice(start, adapter.indexOf("} catch (error) {", start));
  const js = ts.transpile(`let replyReader = null; ${body}; return { requestPayload, replyReader };`, {
    target: ts.ScriptTarget.ES2022,
  });
  const send = (chatAudio: boolean, extra: object, voice: { mode: string; model: string } = { mode: "off", model: "" }) =>
    JSON.parse(
      JSON.stringify(
        new Function(
          "activeModel",
          "requestPayload",
          "canSpeakReplyDirectly",
          "wantsSpokenReply",
          "voiceShapesRun",
          "sideChat",
          "useChatRuntimeStore",
          js,
        )(
          { speaks: true, chatAudio },
          { model: "lfm3", audio_base64: "UklGRg==", ...extra },
          canSpeakReplyDirectly,
          wantsSpokenReply,
          (side: boolean) => !side && voice.mode === "active",
          false,
          { getState: () => ({ selectedVoiceModelId: voice.model }) },
        ),
      ),
    );
  for (const extra of [{ enable_tools: true }, { stop: ["\nUser:"] }]) {
    const direct = send(false, extra);
    assert.deepEqual(direct.requestPayload.modalities, ["text", "audio"], JSON.stringify(extra));
    assert.equal(direct.requestPayload.stop, undefined);
    assert.equal(direct.replyReader, null);
    const read = send(true, extra);
    assert.deepEqual(read, { requestPayload: { model: "lfm3", audio_base64: "UklGRg==", ...extra }, replyReader: "lfm3" });
  }
  assert.equal(send(false, { image_base64: "x" }).requestPayload.modalities, undefined);

  // Voice mode speaks a reply that came without speech itself, and an audio.cpp voice reads every reply.
  const own = { mode: "active", model: VOICE_CHAT_MODEL_VOICE };
  assert.deepEqual(send(true, {}, own).requestPayload.modalities, ["text", "audio"]);
  assert.equal(send(true, { enable_tools: true }, own).replyReader, null);
  for (const extra of [{}, { enable_tools: true }]) {
    const other = send(true, extra, { mode: "active", model: VOICE_DEFAULT_TTS_MODEL });
    assert.equal(other.requestPayload.modalities, undefined);
    assert.equal(other.replyReader, null);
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

test("the reading keeps inline code, which is part of the sentence", async () => {
  const said = async (text: string) => (await read([{ type: "text", text }])).said;
  assert.deepEqual(await said("The result is `42`."), ["lfm3: The result is 42."]);
  assert.deepEqual(await said("`42`"), ["lfm3: 42"]);
  assert.deepEqual(await said("Use ```x``` or ``a`b``."), ["lfm3: Use x or a`b."]);
  assert.deepEqual(await said("Run `ls`:\n\n- first\n\n  ```sh\n  ls\n  ```\n\n~~~\nout\n~~~\n\nDone `ok`."), [
    "lfm3: Run ls:\nfirst.\nDone ok.",
  ]);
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
  assert.ok(stops > 0 && stops < adapter.indexOf("canSpeakReplyDirectly(requestPayload"));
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
