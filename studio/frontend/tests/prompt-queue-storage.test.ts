import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

type Listener = (event: { data: unknown }) => void;
const channels = new Set<FakeChannel>();
class FakeChannel {
  listeners = new Set<Listener>();
  constructor() {
    channels.add(this);
  }
  addEventListener(_type: string, listener: Listener) {
    this.listeners.add(listener);
  }
  removeEventListener(_type: string, listener: Listener) {
    this.listeners.delete(listener);
  }
  postMessage(data: unknown) {
    for (const channel of channels) {
      if (channel === this) continue;
      for (const listener of channel.listeners) queueMicrotask(() => listener({ data }));
    }
  }
}

let full = false;
const store: Record<string, string> = Object.create({
  getItem: (key: string) => store[key] ?? null,
  setItem: (key: string, value: string) => {
    if (full) throw new Error("full");
    store[key] = value;
  },
  removeItem: (key: string) => delete store[key],
});
Object.assign(globalThis, { window: { localStorage: store }, BroadcastChannel: FakeChannel });

let tabs = 0;
/** A fresh module instance is a separate tab. */
const openTab = (): Promise<typeof import("../src/features/chat/utils/prompt-queue-storage.ts")> =>
  import(`../src/features/chat/utils/prompt-queue-storage.ts?tab=${(tabs += 1)}`);
const queue = (threadId: string, ...prompts: string[]) =>
  new Map([[threadId, prompts.map((prompt) => ({ id: prompt, prompt }))]]);
async function leaveBehind(...prompts: string[]) {
  (await openTab()).savePromptQueues(queue("chat", ...prompts));
  channels.clear();
}

afterEach(() => {
  full = false;
  channels.clear();
  for (const key of Object.keys(store)) delete store[key];
});

test("a reload finds the queue, attachments included, and shares repeat claims", async () => {
  const item = { prompt: "one", attachments: [{ id: "a", name: "notes.txt" }] as never };
  (await openTab()).savePromptQueues(new Map([["chat", [{ id: "1", ...item }]]]));
  channels.clear();
  const tab = await openTab();
  const claims = await Promise.all([tab.claimPromptQueue("chat"), tab.claimPromptQueue("chat")]);
  assert.deepEqual(claims, [[item], [item]]);
  assert.deepEqual(await tab.claimPromptQueue("other"), []);
});

test("a queue another tab holds is neither claimed nor found", async () => {
  const holder = await openTab();
  holder.savePromptQueues(queue("chat", "one"));
  const tab = await openTab();
  assert.deepEqual(await tab.claimPromptQueue("chat"), []);
  assert.deepEqual(await tab.findSavedPromptQueues(), []);
  assert.deepEqual(await holder.claimPromptQueue("chat"), []);
});

for (const listening of [false, true]) {
  test(`only one of two tabs asking at once gets the queue, already listening: ${listening}`, async () => {
    await leaveBehind("one");
    const pair = [await openTab(), await openTab()];
    if (listening) await Promise.all(pair.map((tab) => tab.findSavedPromptQueues()));
    const claims = await Promise.all(pair.map((tab) => tab.claimPromptQueue("chat")));
    assert.deepEqual(claims.map((claim) => claim.length).sort(), [0, 1]);
  });
}

test("finding saved queues does not refuse a tab claiming one", async () => {
  await leaveBehind("one");
  const [finder, opener] = [await openTab(), await openTab()];
  const [found, claimed] = await Promise.all([finder.findSavedPromptQueues(), opener.claimPromptQueue("chat")]);
  assert.deepEqual([found, claimed.length], [["chat"], 1]);
});

test("edits are saved; emptied, forgotten and unsaveable queues are removed", async () => {
  const tab = await openTab();
  tab.savePromptQueues(queue("chat", "one"));
  tab.savePromptQueues(new Map([["chat", [{ id: "one", prompt: "edited" }]]]));
  assert.match(Object.values(store)[0], /edited/);
  full = true;
  tab.savePromptQueues(queue("chat", "next"));
  assert.deepEqual(Object.keys(store), []);
  full = false;
  tab.savePromptQueues(queue("chat", "one"));
  tab.savePromptQueues(new Map());
  assert.deepEqual(Object.keys(store), []);
  Object.assign(store, { "unsloth_prompt_queue:a": "[]", "unsloth_prompt_queue:b": "[]", unrelated: "kept" });
  tab.forgetPromptQueues(["a"]);
  assert.deepEqual(Object.keys(store), ["unsloth_prompt_queue:b", "unrelated"]);
  tab.forgetPromptQueues();
  assert.deepEqual(Object.keys(store), ["unrelated"]);
});

test("unreadable saved data is ignored", async () => {
  store["unsloth_prompt_queue:bad"] = "{broken";
  store["unsloth_prompt_queue:mixed"] = JSON.stringify([null, { prompt: 1 }, { prompt: "ok" }]);
  const tab = await openTab();
  assert.deepEqual(await tab.claimPromptQueue("bad"), []);
  assert.equal((await tab.claimPromptQueue("mixed")).length, 1);
});
