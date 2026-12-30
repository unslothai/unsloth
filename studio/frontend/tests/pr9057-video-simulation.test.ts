// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import ts from "./helpers/typescript.mjs";

import {
  MAX_VIDEO_SIZE,
  VIDEO_ACCEPT,
  getVideoSizeError,
  isVideoFile,
} from "../src/lib/video-utils.ts";
import { AUDIO_ACCEPT, MAX_AUDIO_SIZE } from "../src/lib/audio-utils.ts";

import { readSrc } from "./helpers/kit.ts";

// chat-adapter.ts drags in the whole runtime, so lift the shipped source; renames fail the slice.
const adapterSource = readSrc("features/chat/api/chat-adapter.ts");

function lift(name: string, opener: string): string {
  const start = adapterSource.indexOf(opener);
  assert.ok(start >= 0, `${name} is no longer defined in chat-adapter.ts`);
  const end = adapterSource.indexOf("\n}", start);
  assert.ok(end > start, `could not find the end of ${name}`);
  return adapterSource.slice(start, end + 2);
}

const liftedTs = [
  "function modelVisibleMessage(message) { return message; }",
  lift("extractVideoPartBase64", "function extractVideoPartBase64("),
  lift("findLatestUserVideoBase64", "export function findLatestUserVideoBase64(").replace(
    "export function",
    "function",
  ),
  "return findLatestUserVideoBase64;",
].join("\n\n");

const liftedJs = ts.transpileModule(liftedTs, {
  compilerOptions: { target: ts.ScriptTarget.ES2022 },
}).outputText;

// eslint-disable-next-line @typescript-eslint/no-implied-eval
const findLatestUserVideoBase64 = new Function(liftedJs)() as (
  messages: unknown,
) => string | undefined;

const f = (name: string, type: string) => ({ name, type }) as unknown as File;

// Engines report "" for unknown containers, which makes the extension fallback load-bearing.
const ENGINE_MIME: Record<string, Record<string, string>> = {
  "chrome/edge": {
    "clip.mp4": "video/mp4",
    "clip.mov": "video/quicktime",
    "clip.webm": "video/webm",
    "clip.mkv": "video/x-matroska",
    "clip.avi": "video/x-msvideo",
  },
  firefox: {
    "clip.mp4": "video/mp4",
    "clip.mov": "video/quicktime",
    "clip.webm": "video/webm",
    // Firefox on Windows leans on the registry and routinely reports nothing.
    "clip.mkv": "",
    "clip.avi": "video/x-msvideo",
  },
  safari: {
    "clip.mp4": "video/mp4",
    "clip.mov": "video/quicktime",
    "clip.webm": "video/webm",
    // No UTI for Matroska on stock macOS.
    "clip.mkv": "",
    "clip.avi": "video/avi",
  },
  "windows-no-codec-pack": {
    "clip.mp4": "video/mp4",
    "clip.mov": "",
    "clip.webm": "",
    "clip.mkv": "",
    "clip.avi": "",
  },
};

for (const [engine, table] of Object.entries(ENGINE_MIME)) {
  for (const [name, type] of Object.entries(table)) {
    test(`isVideoFile claims ${name} as reported by ${engine} (type=${JSON.stringify(type)})`, () => {
      assert.equal(isVideoFile(f(name, type)), true);
    });
  }
}

test("an uppercase extension from a Windows share is still a video", () => {
  for (const name of ["CLIP.MP4", "Clip.MoV", "CLIP.MKV", "holiday.AVI", "a.WebM"]) {
    assert.equal(isVideoFile(f(name, "")), true, name);
  }
});

test("a video MIME with no extension at all is still a video", () => {
  assert.equal(isVideoFile(f("recording", "video/mp4")), true);
  assert.equal(isVideoFile(f("recording", "VIDEO/MP4")), true);
});

test("a document that merely mentions a container in its name is not a video", () => {
  for (const name of ["notes-about-mp4.txt", "clip.mp4.pdf", "mp4", "avi.docx", ".mp4x"]) {
    assert.equal(isVideoFile(f(name, "text/plain")), false, name);
  }
});

test("images, audio and documents are never mistaken for video", () => {
  for (const [name, type] of [
    ["a.png", "image/png"],
    ["a.jpg", "image/jpeg"],
    ["a.wav", "audio/wav"],
    ["a.mp3", "audio/mpeg"],
    ["a.m4a", "audio/mp4"],
    ["a.pdf", "application/pdf"],
    ["a.md", "text/markdown"],
  ] as const) {
    assert.equal(isVideoFile(f(name, type)), false, name);
  }
});

// Verbatim copy of @assistant-ui/core's fileMatchesAccept, to simulate dispatch without React.
function fileMatchesAccept(file: { name: string; type: string }, accept: string) {
  if (accept === "*") return true;
  const allowed = accept.split(",").map((t) => t.trim().toLowerCase());
  const ext = `.${file.name.split(".").pop()!.toLowerCase()}`;
  const mime = file.type.toLowerCase();
  for (const t of allowed) {
    if (t.startsWith(".") && t === ext) return true;
    if (t.includes("/") && t === mime) return true;
    if (t.endsWith("/*") && mime.startsWith(`${t.split("/")[0]}/`)) return true;
  }
  return false;
}

// runtime-provider.tsx registration order.
const ADAPTERS: [string, string][] = [
  ["image", "image/jpeg,image/png,image/webp,image/gif"],
  ["audio", AUDIO_ACCEPT],
  ["video", VIDEO_ACCEPT],
  ["text", "text/plain,text/markdown,.txt,.md"],
  ["html", "text/html,.html"],
  ["pdf", "application/pdf,.pdf"],
];

const dispatch = (file: { name: string; type: string }) =>
  ADAPTERS.find(([, accept]) => fileMatchesAccept(file, accept))?.[0] ?? null;

test("every accepted container reaches the video adapter, not a document one", () => {
  for (const table of Object.values(ENGINE_MIME)) {
    for (const [name, type] of Object.entries(table)) {
      assert.equal(dispatch({ name, type }), "video", `${name} ${type}`);
    }
  }
});

test("an audio-only webm still reaches the audio adapter, which is registered first", () => {
  assert.equal(dispatch({ name: "voice.webm", type: "audio/webm" }), "audio");
});

test("an m4a keeps going to audio even though mp4 is a video container", () => {
  assert.equal(dispatch({ name: "voice.m4a", type: "audio/mp4" }), "audio");
});

test("an audio-only 3gp reaches audio while a video 3gp stays video", () => {
  assert.equal(dispatch({ name: "voice.3gp", type: "audio/3gpp" }), "audio");
  assert.equal(dispatch({ name: "clip.3gp", type: "video/3gpp" }), "video");
});

test("adding the video adapter did not steal any pre-existing attachment type", () => {
  const before = ADAPTERS.filter(([n]) => n !== "video");
  const dispatchBefore = (file: { name: string; type: string }) =>
    before.find(([, a]) => fileMatchesAccept(file, a))?.[0] ?? null;
  for (const [name, type] of [
    ["a.png", "image/png"],
    ["a.gif", "image/gif"],
    ["a.wav", "audio/wav"],
    ["a.mp3", "audio/mpeg"],
    ["a.ogg", "audio/ogg"],
    ["a.flac", "audio/flac"],
    ["voice.webm", "audio/webm"],
    ["voice.m4a", "audio/mp4"],
    ["a.txt", "text/plain"],
    ["a.md", "text/markdown"],
    ["a.html", "text/html"],
    ["a.pdf", "application/pdf"],
  ] as const) {
    assert.equal(dispatch({ name, type }), dispatchBefore({ name, type }), `${name} ${type}`);
  }
});

test("the composer's accept attribute is the union, so the picker offers video", () => {
  const union = ADAPTERS.map(([, a]) => a).join(",");
  for (const token of ["video/mp4", "video/quicktime", "video/webm", ".mkv", ".avi", ".mov"]) {
    assert.ok(union.includes(token), token);
  }
  for (const token of ["image/png", "audio/wav", "application/pdf"]) {
    assert.ok(union.includes(token), token);
  }
});

test("the composer cap is exactly 256 MiB", () => {
  assert.equal(MAX_VIDEO_SIZE, 256 * 1024 * 1024);
  assert.equal(MAX_VIDEO_SIZE, 268435456);
});

test("a clip of exactly the cap is accepted, one byte over is refused", () => {
  assert.equal(getVideoSizeError(MAX_VIDEO_SIZE), null);
  assert.equal(getVideoSizeError(MAX_VIDEO_SIZE - 1), null);
  assert.equal(getVideoSizeError(0), null);
  assert.ok(getVideoSizeError(MAX_VIDEO_SIZE + 1));
});

test("the backend ceiling admits every clip this composer admits", () => {
  // _MAX_VIDEO_B64_CHARS in routes/inference.py, padded base64 of the same cap.
  const backendCeiling = 4 * Math.ceil(MAX_VIDEO_SIZE / 3);
  assert.equal(backendCeiling, 357913944);
  const encodedAtCap = 4 * Math.ceil(MAX_VIDEO_SIZE / 3);
  assert.ok(encodedAtCap <= backendCeiling, "the largest allowed clip must not 413");
  assert.ok(Math.floor((MAX_VIDEO_SIZE * 4) / 3) < encodedAtCap);
});

test("video and audio caps stay distinct, so neither gate borrows the other's limit", () => {
  assert.notEqual(MAX_VIDEO_SIZE, MAX_AUDIO_SIZE);
  assert.ok(MAX_VIDEO_SIZE > MAX_AUDIO_SIZE);
});

const userVideo = (data: string, mimeType = "video/mp4") => ({
  role: "user" as const,
  content: [
    { type: "text", text: "what happens here?" },
    { type: "file", data, mimeType },
  ],
});

test("a raw base64 part is returned untouched", () => {
  assert.equal(findLatestUserVideoBase64([userVideo("QUJD")] as never), "QUJD");
});

test("a data URI part is stripped to its payload", () => {
  assert.equal(
    findLatestUserVideoBase64([userVideo("data:video/mp4;base64,QUJD")] as never),
    "QUJD",
  );
});

test("an uppercase MIME from Safari is still recognised as video", () => {
  assert.equal(findLatestUserVideoBase64([userVideo("QUJD", "VIDEO/QUICKTIME")] as never), "QUJD");
});

test("only the newest user turn contributes a clip", () => {
  const messages = [
    userVideo("OLD"),
    { role: "assistant", content: [{ type: "text", text: "ok" }] },
    { role: "user", content: [{ type: "text", text: "and now?" }] },
  ];
  assert.equal(findLatestUserVideoBase64(messages as never), undefined);
});

test("a clip on the newest turn wins over an older one", () => {
  const messages = [
    userVideo("OLD"),
    { role: "assistant", content: [{ type: "text", text: "ok" }] },
    userVideo("NEW"),
  ];
  assert.equal(findLatestUserVideoBase64(messages as never), "NEW");
});

test("a clip carried as an attachment rather than a content part is found", () => {
  const messages = [
    {
      role: "user",
      content: [{ type: "text", text: "hi" }],
      attachments: [{ content: [{ type: "file", data: "ATT", mimeType: "video/webm" }] }],
    },
  ];
  assert.equal(findLatestUserVideoBase64(messages as never), "ATT");
});

test("a non-video file part is never mistaken for a clip", () => {
  for (const mimeType of ["application/pdf", "text/plain", "image/png", "audio/wav", ""]) {
    assert.equal(findLatestUserVideoBase64([userVideo("QUJD", mimeType)] as never), undefined, mimeType);
  }
});

test("a thread with no video and no user turn returns nothing rather than throwing", () => {
  assert.equal(findLatestUserVideoBase64([] as never), undefined);
  assert.equal(
    findLatestUserVideoBase64([{ role: "assistant", content: [{ type: "text", text: "x" }] }] as never),
    undefined,
  );
  assert.equal(findLatestUserVideoBase64([{ role: "user" }] as never), undefined);
});

const recountSource = readSrc("features/chat/utils/refresh-context-usage.ts");

test("recounts decline historical audio only when the selected model replays it", () => {
  const state = {
    params: { checkpoint: "model.gguf" },
    loadedIsGguf: true,
    models: [{ id: "model.gguf", hasAudioInput: true }],
  };
  const audioGuard = [
    "const modelVisibleMessage = (message) => message;",
    "const useChatRuntimeStore = { getState: () => state };",
    "const isServedByLlamaCpp = ({ loadedIsGguf }) => loadedIsGguf;",
    "const isAbandonedAssistantTurn = (message) => message.id === 'abandoned';",
    "const isAnthropicRefusalMessage = () => false;",
    ...[
      "pruneOutboundHistory",
      "extractAudioPartBase64",
      "userAudioClips",
      "latestUserAudioClips",
      "previousAudioTurn",
      "findLatestUserAudioBase64",
      "hasUncountableChatAudio",
    ].map((name) => lift(name, `function ${name}(`)),
    "return hasUncountableChatAudio;",
  ].join("\n");
  const source = ts.transpileModule(audioGuard, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const uncountable = new Function("state", source)(state);
  const audio = { id: "recording", role: "user", content: [{ type: "audio", audio: "UklGRg==" }] };
  const followUp = { id: "follow-up", role: "user", content: [{ type: "text", text: "What was said?" }] };
  assert.equal(uncountable([audio, followUp]), true);
  assert.equal(uncountable([audio, { id: "abandoned", role: "assistant" }, followUp]), false);
  state.models[0].hasAudioInput = false;
  assert.equal(uncountable([audio, followUp]), false);
  assert.equal(uncountable([audio]), true);
});

function videoHelpers(state: unknown) {
  const videoGuard = [
    "const modelVisibleMessage = (message) => message;",
    "const useChatRuntimeStore = { getState: () => state };",
    "const isServedByLlamaCpp = ({ loadedIsGguf }) => loadedIsGguf;",
    "const isAbandonedAssistantTurn = (message) => message.id === 'abandoned';",
    "const isExternalModelId = (id) => id.startsWith('external:');",
    "const resolveExternalRouting = () => ({ kind: 'external', provider: state.provider });",
    "const providerCompactionConnectionKey = (id, url) => id + url;",
    "const isAnthropicRefusalMessage = () => false;",
    ...[
      "pruneOutboundHistory",
      "extractVideoPartBase64",
      "findLatestUserVideoBase64",
      "previousVideoTurn",
      "hasUncountableChatVideo",
    ].map((name) => lift(name, `function ${name}(`)),
    "return { previousVideoTurn, hasUncountableChatVideo };",
  ].join("\n");
  const source = ts.transpileModule(videoGuard, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  }).outputText;
  return new Function("state", source)(state);
}

test("connected follow-ups replay only the latest clip accepted by this model and connection", () => {
  const provider = { id: "one", baseUrl: "/original", providerType: "vllm", apiType: "chat_completions" };
  const state = { provider, params: { checkpoint: "external:one:clip" } };
  const { previousVideoTurn, hasUncountableChatVideo } = videoHelpers(state);
  const clip = { id: "clip", ...userVideo("QUJD") };
  const modelStamp = { modelId: state.params.checkpoint, videoConnectionKey: "one/original" };
  const answer = { id: "answer", role: "assistant", metadata: { custom: { modelStamp } } };
  const followUp = { id: "ask", role: "user", content: [{ type: "text", text: "What color?" }] };
  const history = [clip, answer, followUp];
  const replay = (messages: unknown[] = history) => previousVideoTurn(messages, { ...state.params, provider });
  assert.equal(hasUncountableChatVideo(history), true);
  assert.deepEqual(replay(JSON.parse(JSON.stringify(history))), {
    id: "clip",
    url: "data:video/mp4;base64,QUJD",
  });
  const replacement = { id: "new", ...userVideo("NEW") };
  assert.equal(replay([clip, answer, replacement]), undefined);
  assert.equal(replay([clip, answer, replacement, answer, followUp]).id, "new");
  assert.equal(replay([clip, followUp]), undefined);
  assert.equal(hasUncountableChatVideo([clip, { ...answer, id: "abandoned" }, followUp]), false);
  assert.equal(replay([clip, { ...answer, metadata: undefined }, followUp]), undefined);
  for (const checkpoint of ["external:one:other", "external:two:clip"]) {
    state.params.checkpoint = checkpoint;
    assert.equal(replay(), undefined);
    assert.equal(hasUncountableChatVideo(history), false);
  }
  state.params.checkpoint = modelStamp.modelId;
  provider.baseUrl = "/edited";
  assert.equal(replay(), undefined);
  provider.baseUrl = "/original";
  provider.providerType = "openai";
  assert.equal(replay(), undefined);
  provider.providerType = "custom";
  provider.apiType = "responses";
  assert.equal(replay(), undefined);
});

test("an earlier clip is not sent again once the connection's saved address has changed", async () => {
  const provider = { id: "one", baseUrl: "http://a.test/v1", apiType: "chat_completions" };
  const row = { id: "one", base_url: provider.baseUrl, api_type: "chat_completions" };
  let list = async (): Promise<unknown[]> => [row];
  const source = ts.transpileModule(
    lift("unlessConnectionMoved", "async function unlessConnectionMoved<"),
    { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
  ).outputText;
  const unlessConnectionMoved = new Function(
    "listProviderConfigs",
    "savedConnectionFields",
    "providerCompactionConnectionKey",
    `${source}\nreturn unlessConnectionMoved;`,
  )(
    () => list(),
    (saved: typeof row) => ({ baseUrl: saved.base_url, apiType: saved.api_type }),
    (...parts: unknown[]) => JSON.stringify(parts),
  );
  const clip = { id: "clip" };
  assert.equal(await unlessConnectionMoved(clip, provider), clip);
  assert.equal(await unlessConnectionMoved(undefined, provider), undefined);
  row.base_url = "http://b.test/v1";
  assert.equal(await unlessConnectionMoved(clip, provider), undefined);
  list = async () => [];
  assert.equal(await unlessConnectionMoved(clip, provider), undefined);
  list = async () => {
    throw new Error("offline");
  };
  assert.equal(await unlessConnectionMoved(clip, provider), undefined);
  assert.match(adapterSource, /const replayVideo = externalProvider\s+\? await unlessConnectionMoved\(/);
});

test("a text follow-up replays the earlier clip on its original turn for a video GGUF", () => {
  const state = {
    params: { checkpoint: "model.gguf" },
    loadedIsGguf: true,
    models: [{ id: "model.gguf", hasVideoInput: true }],
  };
  const { previousVideoTurn, hasUncountableChatVideo } = videoHelpers(state);
  const clip = { id: "clip", ...userVideo("QUJD", "video/webm") };
  const answer = { id: "answer", role: "assistant", content: [{ type: "text", text: "OK" }] };
  const followUp = { id: "follow-up", role: "user", content: [{ type: "text", text: "Color?" }] };
  assert.deepEqual(previousVideoTurn([clip, answer, followUp]), {
    id: "clip",
    url: "data:video/webm;base64,QUJD",
  });
  assert.equal(previousVideoTurn([clip]), undefined);
  assert.equal(previousVideoTurn([clip, answer, { id: "new", ...userVideo("NEW") }]), undefined);
  assert.equal(previousVideoTurn([followUp, answer, followUp]), undefined);
  assert.equal(hasUncountableChatVideo([clip, answer, followUp]), true);
  state.models[0].hasVideoInput = false;
  assert.equal(hasUncountableChatVideo([clip, answer, followUp]), false);

  const outbound = adapterSource.slice(
    adapterSource.indexOf("const replayVideo ="),
    adapterSource.indexOf("return isExternalRequest"),
  );
  assert.match(outbound, /isGgufForCompaction && activeModel\?\.hasVideoInput/);
  assert.match(outbound, /message\.id === replayVideo\.id/);
  assert.match(outbound, /type: "video_url" as const, video_url: \{ url: replayVideo\.url \}/);
});

test("the recount declines a video turn, as it already declines image and audio", () => {
  // toOpenAIMessages has no video branch and count_tokens 503s on video, so the recount bails.
  assert.ok(recountSource.includes("messagesContainImage(runMessages)"));
  assert.ok(recountSource.includes("hasUncountableChatAudio(runMessages)"));
  assert.ok(
    recountSource.includes("hasUncountableChatVideo(runMessages)"),
    "refresh-context-usage.ts must decline a turn carrying a video",
  );
});

test("the video bail is paid before the branch signature hashes the base64", () => {
  // branchSignature stringifies every part on the UI thread; a 256 MB clip is ~341 MB of base64.
  const bail = recountSource.indexOf("hasUncountableChatVideo(runMessages)");
  const hash = recountSource.indexOf("countedBranch = branchSignature(");
  assert.ok(bail >= 0 && hash >= 0);
  assert.ok(bail < hash, "the video bail must run before branchSignature");
});

test("an old persisted thread with no file parts at all is unaffected", () => {
  const legacy = [
    { role: "user", content: [{ type: "text", text: "hello" }] },
    { role: "assistant", content: [{ type: "text", text: "hi" }] },
    {
      role: "user",
      content: [
        { type: "text", text: "look" },
        { type: "image", image: "data:image/png;base64,AA" },
      ],
    },
  ];
  assert.equal(findLatestUserVideoBase64(legacy as never), undefined);
});
