// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";

import { sideChatHistory } from "../src/features/chat/lib/side-chat.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { createSsrServer } from "./helpers/vite-ssr.ts";

const browser = installLocalStorageFake();
Object.assign(window, { setTimeout, clearTimeout, dispatchEvent: () => true });
Object.assign(window.location, { href: "http://localhost/", origin: "http://localhost" });
Object.assign(document, {
  head: { appendChild() {} },
  documentElement: { style: {} },
  createElement: () => ({ appendChild() {} }),
  createTextNode: () => ({}),
});
const later = globalThis.setTimeout;
Object.assign(globalThis, {
  BroadcastChannel: undefined,
  MessageChannel: undefined,
  requestAnimationFrame: setImmediate,
  cancelAnimationFrame: clearImmediate,
  setTimeout: (...args: Parameters<typeof later>) => later(...args).unref(),
});

let sent: { messages: { role: string; content: string | { text?: string }[] }[] }[] = [];
const chunk = (delta: object, finish_reason: string | null) =>
  `data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", choices: [{ index: 0, delta, finish_reason }] })}\n\n`;
globalThis.fetch = (async (url, init) => {
  const { pathname } = new URL(String(url), "http://localhost");
  if (pathname !== "/v1/chat/completions")
    return Response.json(pathname.endsWith("/agents-md") ? { text: "" } : { active_model: "local" });
  sent.push(JSON.parse(String(init?.body)));
  return new Response(`${chunk({ content: "47 euros." }, null)}${chunk({}, "stop")}data: [DONE]\n\n`, {
    headers: { "Content-Type": "text/event-stream" },
  });
}) as typeof fetch;

const vite = await createSsrServer();
after(() => vite.close());
const { createOpenAIStreamAdapter } = await vite.ssrLoadModule("/src/features/chat/api/chat-adapter.ts");
const { useChatRuntimeStore } = await vite.ssrLoadModule("/src/features/chat/stores/chat-runtime-store.ts");
const { useCharactersStore } = await vite.ssrLoadModule("/src/features/characters/store.ts");
const { markThreadIncognito } = await vite.ssrLoadModule("/src/features/chat/utils/chat-history-storage.ts");
const { saveExternalProviders } = await vite.ssrLoadModule("/src/features/chat/external-providers.ts");

const CONNECTED = "external::p::m";
saveExternalProviders([
  { id: "p", providerType: "custom", backendProviderType: "custom", name: "Mine", baseUrl: "http://localhost:9/v1", models: ["m"], createdAt: 1, updatedAt: 1 },
]);
useCharactersStore.setState({ indexLoaded: true });
markThreadIncognito("side");

test("a detached chat remembers a tool only in memory", () => {
  const scope = "side:side";
  useChatRuntimeStore.getState().allowToolAlways(scope, "read_file");
  assert.ok(useChatRuntimeStore.getState().alwaysAllowToolsBySession.get(scope)?.has("read_file"));
  assert.equal([...browser.store.keys()].some((key) => key.startsWith("unsloth_chat_always_allow")), false);
});

let ids = 0;
const say = (role: string, text: string, extra = {}) =>
  ({ id: `m${ids++}`, role, createdAt: new Date(1), content: [{ type: "text", text }], ...extra });
const withFile = (name: string, text: string) => [
  say("user", "What is this?", { attachments: [{ id: name, type: "document", name, content: [{ type: "text", text }] }] }),
  say("assistant", "An agreement."),
];
const pages = (flat: string, size: number) =>
  `The tenant of ${flat} keeps to the rules of the house and pays the rent on time. `.repeat(Math.ceil(size / 90));
const lease = pages("flat one", 28_000);

const defaults = {
  settingsHydrated: true, supportsTools: true, toolsEnabled: false, codeToolsEnabled: false, autoCompactPercent: 0,
  externalContextWindows: {}, runningByThreadId: {}, localRunByThreadId: {}, loadedContextLength: 32_768, loadedParallelSlots: null,
};
const running = (id: string, local = true) => ({ runningByThreadId: { [id]: true }, localRunByThreadId: local ? { [id]: true } : {} });
type Question = { chat?: object[]; state?: object; checkpoint?: string; systemPrompt?: string; earlier?: object[]; question?: object; carried?: object };
async function ask({ chat = withFile("lease.pdf", lease), state = {}, checkpoint = "local", systemPrompt = "", earlier = [], question = {}, carried }: Question = {}) {
  sent = [];
  const { params } = useChatRuntimeStore.getState();
  useChatRuntimeStore.setState({ ...defaults, params: { ...params, checkpoint, systemPrompt }, ...state });
  const messages = chat as Parameters<typeof sideChatHistory>[0];
  const run = createOpenAIStreamAdapter({
    modelType: "base",
    side: { context: () => sideChatHistory(messages), messages: () => messages, chat: () => "single:main" },
  }).run({
    messages: [...earlier, say("user", "What is the late fee?", question)],
    runConfig: carried ? { custom: { unslothContinuation: carried } } : {}, abortSignal: new AbortController().signal, unstable_threadId: "side",
  });
  let reply;
  for await (const update of run) reply = update;
  assert.ok(reply);
  const request = sent[0].messages.filter(({ role }) => role !== "system");
  const got = request.slice(0, request.length - earlier.length - (carried ? 2 : 1));
  const text = got.flatMap(({ content }) => (typeof content === "string" ? content : content.map((part) => part.text ?? ""))).filter(Boolean).join("\n");
  return { text, asUsual: text === sideChatHistory(messages).map(({ content }) => content).join("\n") };
}

test("a main-chat photo shares the file budget only when sent, and keeps its pixels", async () => {
  const chat = withFile("lease.pdf", lease);
  const image = "data:image/png;base64," + "A".repeat(200_000);
  const picture = { id: "p", type: "image", name: "view.png", content: [{ type: "image", image }] };
  const document = { id: "lease", type: "document", name: "lease.pdf", content: [{ type: "text", text: lease }] };
  const turn = { ...chat[0], attachments: [picture, document] };
  for (const [vision, size, whole] of [[false, 32768, true], [true, 16384, false], [true, 65536, true]] as const) {
    const { text } = await ask({
      chat: [turn, chat[1]],
      state: { loadedIsMultimodal: vision, loadedContextLength: size, models: [{ id: "local", isVision: vision }] },
    });
    assert.equal(text.includes(lease), whole);
    assert.equal(text.includes("view.png"), !vision);
    assert.equal(JSON.stringify(sent[0].messages).includes(image), vision);
  }
});

test("a side chat sends the whole attached file when the model has room for it", async () => {
  for (const loadedContextLength of [16_384, 32_768, 65_536, 262_144])
    assert.ok((await ask({ state: { loadedContextLength } })).text.includes(lease), String(loadedContextLength));
  assert.ok((await ask({ state: { toolsEnabled: true, codeToolsEnabled: true } })).text.includes(lease));
});

test("every long file gets the same larger share, and one the chat has long moved on from stays out", async () => {
  const flats = ["flat one", "flat two", "flat three", "flat four"];
  const four = flats.flatMap((flat) => withFile(`${flat}.pdf`, pages(flat, 30_000)));
  const shares = ({ text }: { text: string }) => flats.map((flat) => text.split(`tenant of ${flat} `).length - 1);
  const [first, ...rest] = shares(await ask({ chat: four }));
  assert.ok(first > 170 && rest.every((share) => Math.abs(share - first) < 6), JSON.stringify([first, ...rest]));
  const talk = Array.from({ length: 60 }, (_, index) => say(index % 2 ? "assistant" : "user", "word ".repeat(300)));
  const { text } = await ask({ chat: [...withFile("old.pdf", pages("flat two", 9_000)), ...talk, ...withFile("lease.pdf", lease)], state: { loadedContextLength: 262_144 } });
  assert.ok(text.includes(lease));
  assert.ok(!text.includes("flat two"));
});

test("a side chat sends what it always did when the context is small, unknown or taken", async () => {
  const talk = Array.from({ length: 40 }, (_, index) => say(index % 2 ? "assistant" : "user", "word ".repeat(500)));
  for (const question of [
    { state: { loadedContextLength: 8_192 } },
    { state: { autoCompactPercent: 20 } },
    { checkpoint: CONNECTED },
    { state: { loadedContextLength: 16_384 }, systemPrompt: "Be kind. ".repeat(2_000) },
    { state: { loadedContextLength: 16_384, ...running("main") } },
    { state: running("another") },
    { earlier: talk },
  ])
    assert.ok((await ask(question)).asUsual, JSON.stringify(question).slice(0, 200));
  assert.ok((await ask({ state: { loadedContextLength: 65_536, ...running("main") } })).text.includes(lease));
});

test("a connected model's reply takes no room from a local side chat", async () => {
  const log = [say("user", "word ".repeat(20_000)), ...withFile("lease.pdf", lease)];
  assert.ok((await ask({ state: running("another", false) })).text.includes(lease));
  assert.ok((await ask({ chat: log, state: running("main", false) })).text.includes(lease));
});

test("a side chat beside an answer still coming leaves room for both replies, as the server does", async () => {
  const { params } = useChatRuntimeStore.getState();
  const chat = [say("user", "word ".repeat(2_200)), say("assistant", "Noted."), ...withFile("lease.pdf", lease)];
  const beside = (maxTokens: number, state = {}) => {
    useChatRuntimeStore.setState({ params: { ...params, maxTokens } });
    return ask({ chat, state: { ...running("main"), ...state } });
  };
  assert.ok((await beside(8_192)).asUsual);
  for (const maxTokens of [1_000, 0, 32_768]) assert.ok((await beside(maxTokens)).text.includes(lease), String(maxTokens));
  assert.ok((await beside(8_192, { loadedParallelSlots: 1 })).text.includes(lease));
  const tools = (loadedParallelSlots: number) => beside(1_000, { toolsEnabled: true, loadedContextLength: 65_536, loadedParallelSlots });
  assert.ok(!(await tools(2)).text.includes(lease));
  assert.ok((await tools(4)).text.includes(lease));
  useChatRuntimeStore.setState({ params });
});

test("everything else that is sent takes its room from the files", async () => {
  const log = "data: " + "word ".repeat(20_000);
  const attached = (part: object) => ({ attachments: [{ id: "a", type: "document", name: "a", content: [part] }] });
  const photos = Array.from({ length: 5 }, () => ({ type: "image", image: "data:image/png;base64,AAAA" }));
  const sees = { models: [{ id: "local", isVision: true, hasAudioInput: true }], loadedIsMultimodal: true, loadedIsGguf: true };
  const audio = { type: "audio", audio: { data: "AAAA", format: "wav" } };
  const main = running("main");
  for (const [name, question] of Object.entries({
    "a partial answer": { carried: { partial: "word ".repeat(20_000) } },
    "a carried thought": { carried: { partial: "", reasoning: "word ".repeat(20_000) }, state: { loadedIsGguf: true } },
    "a pasted event log": { question: { content: [{ type: "text", text: log }] } },
    "an attached event log": { question: attached({ type: "text", text: log }) },
    "a log in the running main chat": { chat: [say("user", log), ...withFile("lease.pdf", lease)], state: main },
    "photos": { question: { content: photos }, state: sees },
    "photos in the running main chat": { chat: [say("user", "See", { content: photos }), ...withFile("lease.pdf", lease)], state: main },
    "a clip": { question: attached(audio), state: sees },
    "a clip from before": { earlier: [say("user", "Listen", attached(audio)), say("assistant", "Rain.")], state: sees },
    "a clip in the running main chat": { chat: [say("user", "Listen", attached(audio)), ...withFile("lease.pdf", lease)], state: main },
  } as Record<string, Question>))
    assert.ok((await ask(question)).asUsual, name);
  assert.ok((await ask({ question: { content: photos.slice(0, 1) }, state: sees })).text.length < 20_000);
  assert.ok((await ask({ carried: { partial: "It is" } })).text.includes(lease));
  assert.ok((await ask({ question: { content: photos.slice(0, 1) }, state: { ...sees, loadedContextLength: 65_536 } })).text.includes(lease));
});

test("a third of the context stays free, and another one for what tools bring in", async () => {
  const chat = withFile("lease.pdf", pages("flat one", 900_000));
  const length = async (state = {}) => (await ask({ chat, state })).text.length;
  const [alone, withTools] = [await length(), await length({ toolsEnabled: true })];
  assert.equal(await length({ toolsEnabled: true, supportsTools: false }), alone);
  const window = 32_768 * 0.75;
  assert.ok(alone > window * 2 && alone < (window * 4 * 2) / 3, String(alone));
  assert.ok(withTools > window && withTools < alone * 0.8, String(withTools));
});

test("a connected model gets whole files, but no more of the rest of a long chat than before", async () => {
  const chat = [...Array.from({ length: 30 }, (_, index) => say(index % 2 ? "assistant" : "user", "word ".repeat(4_000))), ...withFile("lease.pdf", lease)];
  for (const window of [200_000, 1e12]) {
    const { text } = await ask({ chat, checkpoint: CONNECTED, state: { loadedContextLength: 8_192, externalContextWindows: { [CONNECTED]: { window, displayOnly: false } } } });
    assert.ok(text.includes(lease));
    assert.ok(text.length - lease.length < 48_000 - 12_000 + 200, String(text.length));
  }
});

test("a connected model keeps room for the longest reply it may give", async () => {
  const { params } = useChatRuntimeStore.getState();
  const reply = (maxTokens: number, window = 32_768) => {
    useChatRuntimeStore.setState({ params: { ...params, maxTokens } });
    return ask({ checkpoint: CONNECTED, state: { autoCompactEnabled: false, externalContextWindows: { [CONNECTED]: { window, displayOnly: false } } } });
  };
  assert.ok((await reply(4_000)).text.includes(lease));
  assert.ok((await reply(28_000)).asUsual);
  assert.equal((sent[0] as { max_tokens?: number }).max_tokens, 28_000);
  assert.ok(!(await reply(24_000)).text.includes(lease));
  assert.ok((await reply(28_000, 200_000)).text.includes(lease));
  useChatRuntimeStore.setState({ params });
});

test("Side chat can read a fee in the middle of a tool result when it fits", async () => {
  const output = Array.from({ length: 60 }, (_, i) =>
    `Lease ${i + 1} – late fee per day after the third missed payment: $${i + 17}`,
  ).join("\n");
  const tool = { type: "tool-call", toolName: "python", args: { code: "print(fees)" }, result: { text: output } };
  const chat = [say("user", "Calculate my fees"), say("assistant", "", { content: [tool] })];
  const row = output.split("\n")[29];
  const { text } = await ask({ chat });
  assert.ok(text.includes(row));
  assert.ok((await ask({ chat, state: { loadedContextLength: 1024 } })).asUsual);
  assert.ok((await ask({ chat, state: running("another") })).asUsual);
  const files = await ask({ chat: [...withFile("lease.pdf", lease), ...chat], state: { loadedContextLength: 16_384 } });
  assert.ok(files.text.includes(lease) && !files.text.includes(row));
  const both = await ask({ chat: [...withFile("lease.pdf", lease), ...chat], state: { loadedContextLength: 65536 } });
  assert.ok(both.text.includes(lease));
  assert.ok(both.text.includes(row));
});
