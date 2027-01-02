// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";
import { createSsrServer } from "./helpers/vite-ssr.ts";

installLocalStorageFake();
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

type Sent = { role: string; content?: string; tool_calls?: { id: string }[]; extra_content?: unknown };
let sent: Sent[] = [];
let lines: string[] = [];
let admitted: { assistantClaudeParent?: string } | undefined;
const DONE = "data: [DONE]\n\n";
const line = (event: object) => `data: ${JSON.stringify(event)}\n\n`;
const chunk = (delta: object, finish_reason: string | null = null) =>
  line({ id: "c", object: "chat.completion.chunk", choices: [{ index: 0, delta, finish_reason }] });
globalThis.fetch = (async (url, init) => {
  const { pathname } = new URL(String(url), "http://localhost");
  if (pathname === "/api/inference/chat-runs") {
    admitted = JSON.parse(String(init?.body));
    if (!admitted?.assistantClaudeParent) return Response.json({ detail: "Thread not found" }, { status: 404 });
    const detail = [{ type: "extra_forbidden", loc: ["body", "assistantClaudeParent"], msg: "Extra inputs are not permitted" }];
    return Response.json({ detail }, { status: 422 });
  }
  if (pathname !== "/v1/chat/completions") return Response.json(pathname.endsWith("/agents-md") ? { text: "" } : {});
  sent = JSON.parse(String(init?.body)).messages;
  const body = new ReadableStream({
    start(stream) {
      stream.enqueue(new TextEncoder().encode(lines.join("")));
      if (lines.at(-1) === DONE) stream.close();
      init?.signal?.addEventListener("abort", () => stream.error(init.signal!.reason));
    },
  });
  return new Response(body, { headers: { "Content-Type": "text/event-stream" } });
}) as typeof fetch;

const vite = await createSsrServer();
after(() => vite.close());
const { createOpenAIStreamAdapter } = await vite.ssrLoadModule("/src/features/chat/api/chat-adapter.ts");
const { useChatRuntimeStore } = await vite.ssrLoadModule("/src/features/chat/stores/chat-runtime-store.ts");
const { useCharactersStore } = await vite.ssrLoadModule("/src/features/characters/store.ts");
const { markThreadIncognito } = await vite.ssrLoadModule("/src/features/chat/utils/chat-history-storage.ts");
const { saveExternalProviders } = await vite.ssrLoadModule("/src/features/chat/external-providers.ts");
const { updateThreadMessage } = await vite.ssrLoadModule("/src/features/chat/utils/update-thread-message.ts");

saveExternalProviders([
  { id: "p", providerType: "anthropic", backendProviderType: "anthropic", name: "Claude", baseUrl: "https://api.anthropic.com/v1", models: ["claude-opus-5-5"], hasApiKey: true, createdAt: 1, updatedAt: 1 },
]);
useCharactersStore.setState({ indexLoaded: true });
markThreadIncognito("chat");
const { params } = useChatRuntimeStore.getState();
useChatRuntimeStore.setState({
  settingsHydrated: true,
  supportsTools: true,
  toolsEnabled: true,
  params: { ...params, checkpoint: "external::p::claude-opus-5-5", systemPrompt: "" },
});

// The backend sends a step's signed blocks before the calls they belong to.
const thought = (n: number) => ({ type: "thinking", thinking: `Step ${n}.`, signature: `signed-${n}` });
const step = (n: number, calls = [`toolu_${n}`], done = true, nudges?: object[]) => [
  chunk({ content: `<think>Step ${n}.</think>` }),
  chunk({
    extra_content: {
      anthropic: {
        nudges,
        content: [thought(n), ...calls.map((id) => ({ type: "tool_use", id, name: "web_search", input: { query: id } }))],
      },
    },
  }),
  ...calls.map((id, index) =>
    chunk({ tool_calls: [{ index, id, type: "function", function: { name: "web_search", arguments: `{"query": "${id}"}` } }] }),
  ),
  chunk({}, "tool_calls"),
  ...calls.map((id) =>
    line({ type: "tool_start", tool_name: "web_search", tool_call_id: id, arguments: { query: id }, provenance: { source: "local", round_id: n } }),
  ),
  ...(done ? calls.map((id) => line({ type: "tool_end", tool_name: "web_search", tool_call_id: id, result: `Page ${id}` })) : []),
];
const answer = [chunk({ content: "The number is 42." }), chunk({}, "stop"), DONE];

type Reply = { content: { type: string }[]; metadata: { custom: Record<string, unknown> } };
let ids = 0;
const user = (text: string) => ({ id: `m${ids++}`, role: "user", createdAt: new Date(1), content: [{ type: "text", text }] });
async function ask(messages: object[], stream: string[], carried?: object, partial = "", threadId = "chat"): Promise<Reply & { id: string; role: string }> {
  lines = stream;
  const stop = new AbortController();
  const run = createOpenAIStreamAdapter({ modelType: "base" }).run({
    messages,
    runConfig: carried || partial ? { custom: { unslothContinuation: { partial, carried } } } : {},
    abortSignal: stop.signal,
    unstable_threadId: threadId,
    unstable_assistantMessageId: `m${ids}`,
  });
  let reply: Reply | undefined;
  try {
    for await (const update of run) {
      reply = update;
      const calls = update.content.filter(({ type }: { type: string }) => type === "tool-call").length;
      if (stream.at(-1) !== DONE && calls === 2) stop.abort();
    }
  } catch (error) {
    if (!stop.signal.aborted) throw error;
  }
  assert.ok(reply);
  return JSON.parse(JSON.stringify({ id: `m${ids++}`, role: "assistant", createdAt: new Date(1), ...reply }));
}
const signed = () =>
  sent.filter((message) => message.tool_calls).map((message) => message.extra_content as { anthropic?: { content: object[] } } | undefined);

test("the message after a Claude tool reply carries each step's signed thinking, where Claude wrote it", async () => {
  const question = user("Look it up.");
  const reply = await ask([question], [...step(1), ...step(2, ["toolu_2a", "toolu_2b"]), ...answer]);
  await ask([question, reply, user("Thanks.")], answer);
  assert.deepEqual(signed(), [
    { anthropic: { content: [thought(1), { type: "tool_use", id: "toolu_1" }] } },
    { anthropic: { content: [thought(2), { type: "tool_use", id: "toolu_2a" }, { type: "tool_use", id: "toolu_2b" }] } },
  ]);
  assert.ok(!sent.some((message) => !message.tool_calls && message.extra_content));
});

test("a reply stopped in its second tool step keeps the first step's thinking", async () => {
  const question = user("Look it up.");
  const reply = await ask([question], [...step(1), ...step(2, ["toolu_2"], false)]);
  await ask([question, reply, user("Go on.")], answer);
  assert.deepEqual(signed()[0], { anthropic: { content: [thought(1), { type: "tool_use", id: "toolu_1" }] } });
});

test("a resumed reply keeps the thinking from before the stop and after it", async () => {
  const question = user("Look it up.");
  const stopped = await ask([question], [...step(1), ...step(2, ["toolu_2"], false)]);
  const carried = { ...stopped, content: stopped.content.slice(0, 2) };
  const reply = await ask([question], [...step(3), ...answer], carried);
  assert.deepEqual(signed(), [{ anthropic: { content: [thought(1), { type: "tool_use", id: "toolu_1" }] } }]);
  await ask([question, reply, user("Thanks.")], answer);
  assert.deepEqual(
    signed().map((extra) => extra?.anthropic?.content[0]),
    [thought(1), thought(3)],
  );
});

test("Continue preserves the partial and the user instruction before the resumed tool step", async () => {
  const question = user("Look it up.");
  const partial = "First I checked the index.";
  const reply = await ask([question], [...step(1), ...step(2), ...answer], undefined, partial);
  const prefix = sent.slice(-2);
  assert.equal(prefix[0].content, partial);
  assert.equal(prefix[1].role, "user");
  await ask([question, reply, user("Thanks.")], answer);
  const first = sent.findIndex((message) => message.tool_calls);
  assert.deepEqual(sent.slice(first - 2, first), prefix);
  assert.equal(sent.filter((m) => m.content?.includes(partial)).length, 1);
  assert.deepEqual(signed().map((extra) => extra?.anthropic?.content[0]), [thought(1), thought(2)]);
});

test("a nudged Claude tool step keeps the preceding assistant and user turns", async () => {
  const question = user("Look it up.");
  const text = "I'll search for that now.";
  const blocks = [thought(0), { type: "text", text }];
  const prompt = "Call web_search now.";
  const reply = await ask([question], [
    chunk({ content: text }), chunk({ extra_content: { anthropic: { content: blocks } } }),
    chunk({}, "stop"), ...step(1, undefined, true, [{ blocks, text, prompt }]), ...step(2), ...answer,
  ]);
  await ask([question, reply, user("Thanks.")], answer);
  const first = sent.findIndex((m) => m.tool_calls);
  assert.deepEqual(sent.slice(first - 2, first), [
    { role: "assistant", content: text, extra_content: { anthropic: { content: blocks } } },
    { role: "user", content: prompt },
  ]);
  assert.equal(sent.filter((m) => m.content?.includes(text)).length, 1);
  assert.equal(sent.filter((m) => m.content === prompt).length, 1);
  assert.deepEqual(signed().map((extra) => extra?.anthropic?.content[0]), [thought(1), thought(2)]);
});

test("an edited reply is sent as edited, without the thinking of the old one", async () => {
  const question = user("Look it up.");
  const reply = await ask([question], [...step(1), ...answer]);
  let repo = { messages: [{ parentId: null, message: question }, { parentId: question.id, message: reply }] };
  await updateThreadMessage({
    thread: { export: () => repo, import: (next: typeof repo) => { repo = next; } },
    messageId: reply.id,
    remoteId: undefined,
    newText: "<TOOL 1: web_search>\n\nThe number is 43.",
    isIncognito: true,
  });
  await ask([question, repo.messages[1].message, user("Thanks.")], answer);
  assert.deepEqual(signed(), [undefined]);
  assert.ok(JSON.stringify(sent).includes("The number is 43."));
});

test("a durable run sends the hash its recovered tool steps need to replay", async () => {
  const question = user("Look it up.");
  const reply = await ask([question], [...step(1), ...answer], undefined, "", "saved");
  const { claudeSteps } = reply.metadata.custom;
  const recovered = (claudeParent?: string) => ({ ...reply, metadata: { custom: { claudeSteps, claudeParent } } });
  const claudeParent = admitted?.assistantClaudeParent;
  assert.ok(claudeParent);
  await ask([question, recovered(claudeParent), user("Thanks.")], answer, undefined, "", "saved");
  assert.deepEqual(signed(), [{ anthropic: { content: [thought(1), { type: "tool_use", id: "toolu_1" }] } }]);
  await ask([user("Look elsewhere."), recovered(claudeParent), user("Thanks.")], answer, undefined, "", "saved");
  assert.deepEqual(signed(), [undefined]);
  await ask([question, recovered(), user("Thanks.")], answer, undefined, "", "saved");
  assert.deepEqual(signed(), [undefined]);
});

test("the parent hash is the same over plain HTTP, where the browser has no crypto.subtle", async (t) => {
  const { claudeParents } = await import("../src/features/chat/claude-steps.ts");
  const history = [{ id: "a", role: "user", content: "Größe 😀" }, { id: "b", role: "assistant", content: "42" }];
  const secure = await claudeParents(history, "claude", "opus");
  assert.equal(secure.length, 3);
  t.mock.getter(globalThis.crypto, "subtle", () => undefined);
  assert.deepEqual(await claudeParents(history, "claude", "opus"), secure);
});

test("a reload or a fork keeps the signed thinking", async () => {
  const file = { id: "f", type: "document", name: "a.txt", contentType: "text/plain", status: { type: "complete" }, content: [{ type: "text", text: "notes" }] };
  const live = { ...user(""), content: [], attachments: [{ ...file, file: new File(["notes"], "a.txt") }] };
  const reply = await ask([live], [...step(1), ...answer]);
  const reloaded = { ...live, content: [{ type: "text", text: "" }], attachments: [file] };
  const expected = [{ anthropic: { content: [thought(1), { type: "tool_use", id: "toolu_1" }] } }];
  await ask([reloaded, reply, user("Thanks.")], answer);
  assert.deepEqual(signed(), expected);
  markThreadIncognito("fork");
  await ask([{ ...reloaded, id: "x" }, { ...reply, id: "y" }, user("Thanks.")], answer, undefined, "", "fork");
  assert.deepEqual(signed(), expected);
});

test("a later reply keeps its signed thinking when recovery renames an earlier reply's cards", async () => {
  const [first, second] = [user("Look it up."), user("Look again.")];
  const live = await ask([first], [...step(1), ...answer]);
  const later = await ask([first, live, second], [...step(2), ...answer]);
  const content = live.content.map((part) =>
    part.type === "tool-call" ? { ...part, toolCallId: "toolu_1:run-1:5" } : part,
  );
  assert.notDeepEqual(content, live.content);
  await ask([first, { ...live, content }, second, later, user("Thanks.")], answer);
  assert.deepEqual(signed().map((extra) => extra?.anthropic?.content[0]), [thought(1), thought(2)]);
});
