import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

type Listener = (event: { data: unknown }) => void;
const channels = new Set<FakeChannel>();
/** Delivers to every other channel, like the browser's. */
class FakeChannel {
  listeners: Listener[] = [];
  constructor() {
    channels.add(this);
  }
  addEventListener(_type: string, listener: Listener) {
    this.listeners.push(listener);
  }
  removeEventListener(_type: string, listener: Listener) {
    this.listeners = this.listeners.filter((each) => each !== listener);
  }
  postMessage(data: unknown) {
    for (const channel of channels) {
      if (channel === this) continue;
      for (const listener of channel.listeners) {
        queueMicrotask(() => listener({ data }));
      }
    }
  }
}

let full = false;
const localStorage: Record<string, unknown> = Object.create({
  getItem: (key: string) => (localStorage[key] as string) ?? null,
  setItem: (key: string, value: string) => {
    if (full) throw new DOMException("full", "QuotaExceededError");
    localStorage[key] = value;
  },
  removeItem: (key: string) => {
    delete localStorage[key];
  },
});
Object.assign(globalThis, {
  window: { localStorage },
  BroadcastChannel: FakeChannel,
});

let tabs = 0;
/** A fresh module instance is a separate tab. */
const openTab = () => {
  tabs += 1;
  return import(`../src/features/chat/utils/prompt-queue-storage.ts?tab=${tabs}`) as Promise<
    typeof import("../src/features/chat/utils/prompt-queue-storage.ts")
  >;
};
const queue = (threadId: string, ...prompts: string[]) =>
  new Map([[threadId, prompts.map((prompt) => ({ id: prompt, prompt }))]]);
const texts = (items: { prompt: string }[]) => items.map((item) => item.prompt);

afterEach(() => {
  full = false;
  channels.clear();
  for (const key of Object.keys(localStorage)) delete localStorage[key];
});

test("a reload finds the prompts the last page left, attachments included", async () => {
  const before = await openTab();
  const attachments = [{ id: "a", type: "document", name: "notes.txt", content: [], status: { type: "complete" } }];
  before.savePromptQueues(
    new Map([["chat", [{ id: "1", prompt: "one", attachments: attachments as never }]]]),
  );
  channels.clear();
  const after = await openTab();
  assert.deepEqual(await after.claimPromptQueue("chat"), [{ prompt: "one", attachments }]);
  assert.deepEqual(await after.claimPromptQueue("other"), []);
});

test("a queue another tab still holds is left to it", async () => {
  const holder = await openTab();
  holder.savePromptQueues(queue("chat", "one"));
  const second = await openTab();
  assert.deepEqual(await second.claimPromptQueue("chat"), []);
  assert.deepEqual(await holder.claimPromptQueue("chat"), [], "the holder has it in memory");
});

test("two tabs asking at once do not both restore the queue", async () => {
  (await openTab()).savePromptQueues(queue("chat", "one"));
  channels.clear();
  const [a, b] = [await openTab(), await openTab()];
  const claims = await Promise.all([a.claimPromptQueue("chat"), b.claimPromptQueue("chat")]);
  assert.deepEqual(claims.map((claim) => claim.length).sort(), [0, 1]);
});

test("a second claim in the same tab shares the first one's answer", async () => {
  (await openTab()).savePromptQueues(queue("chat", "one"));
  channels.clear();
  const tab = await openTab();
  const [first, second] = await Promise.all([tab.claimPromptQueue("chat"), tab.claimPromptQueue("chat")]);
  assert.deepEqual([texts(first), texts(second)], [["one"], ["one"]]);
});

test("edits are saved, and a queue that empties or is forgotten is removed", async () => {
  const tab = await openTab();
  tab.savePromptQueues(queue("chat", "one", "two"));
  tab.savePromptQueues(new Map([["chat", [{ id: "two", prompt: "edited" }]]]));
  assert.match(String(Object.values(localStorage)[0]), /edited/);
  tab.savePromptQueues(new Map());
  assert.deepEqual(Object.keys(localStorage), []);
  localStorage["unsloth_prompt_queue:never-opened"] = "[]";
  localStorage.unrelated = "kept";
  tab.forgetPromptQueues(["never-opened"]);
  localStorage["unsloth_prompt_queue:other"] = "[]";
  tab.forgetPromptQueues();
  assert.deepEqual(Object.keys(localStorage), ["unrelated"]);
});

test("a full store drops the older copy, whose prompts may already be sent", async () => {
  const tab = await openTab();
  tab.savePromptQueues(queue("chat", "sent", "next"));
  full = true;
  tab.savePromptQueues(queue("chat", "next"));
  assert.deepEqual(Object.keys(localStorage), []);
});

test("unreadable saved data restores nothing", async () => {
  localStorage["unsloth_prompt_queue:chat"] = "{broken";
  localStorage["unsloth_prompt_queue:mixed"] = JSON.stringify([null, { prompt: 1 }, { prompt: "ok" }]);
  const tab = await openTab();
  assert.deepEqual(await tab.claimPromptQueue("chat"), []);
  assert.deepEqual(texts(await tab.claimPromptQueue("mixed")), ["ok"]);
});

test("saved queues are found without taking them, skipping one another tab holds", async () => {
  (await openTab()).savePromptQueues(queue("closed", "one"));
  channels.clear();
  const holder = await openTab();
  holder.savePromptQueues(queue("open", "two"));
  const tab = await openTab();
  const [found, claimed] = await Promise.all([
    tab.findSavedPromptQueues(),
    (await openTab()).claimPromptQueue("closed"),
  ]);
  assert.deepEqual(found, ["closed"]);
  assert.deepEqual(texts(claimed), ["one"], "looking must not refuse the tab that opens the chat");
});
