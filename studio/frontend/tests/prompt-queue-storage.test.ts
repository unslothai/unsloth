import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { readTextAttachmentOnce } from "../src/features/chat/text-attachment-accept.ts";
import type { QueuedPrompt } from "../src/features/chat/utils/queued-text-attachments.ts";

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
async function restore(tab: Awaited<ReturnType<typeof openTab>>, threadId: string) {
  return (await tab.claimPromptQueue(threadId)) ? tab.takeClaimedPromptQueue(threadId) : [];
}
async function leaveBehind(...prompts: string[]) {
  (await openTab()).savePromptQueues(queue("chat", ...prompts));
  channels.clear();
}

afterEach(() => {
  full = false;
  channels.clear();
  for (const key of Object.keys(store)) delete store[key];
});

test("reloads keep the queue, attached files included, and share repeat claims", async () => {
  const file = new File(["a,b"], "notes.csv", { type: "text/csv" });
  await readTextAttachmentOnce(file);
  const attachments = [{ id: "a", name: "notes.csv" }] as never;
  let items: QueuedPrompt[] = [{ prompt: "one", attachments, attachmentFiles: [file] }];
  for (const _reload of [1, 2]) {
    const old = await openTab();
    old.savePromptQueues(new Map([["chat", items.map((item) => ({ id: "1", ...item }))]]));
    channels.clear();
    const tab = await openTab();
    const claims = await Promise.all([tab.claimPromptQueue("chat"), tab.claimPromptQueue("chat")]);
    assert.deepEqual(claims, [true, true]);
    assert.equal(await tab.claimPromptQueue("other"), false);
    items = tab.takeClaimedPromptQueue("chat");
    assert.deepEqual(tab.takeClaimedPromptQueue("chat"), []);
    assert.deepEqual([items.length, items[0].prompt, items[0].attachments], [1, "one", attachments]);
    const [restored] = items[0].attachmentFiles!;
    assert.deepEqual([restored.name, restored.type, await restored.text()], ["notes.csv", "text/csv", "a,b"]);
    assert.deepEqual(Object.keys(store), []);
  }
});

test("a file that is not UTF-8 comes back byte for byte after two reloads", async () => {
  const xml = '<?xml version="1.0" encoding="ISO-8859-1"?><a>caf\u00e9</a>';
  const bytes = Uint8Array.from(xml, (char) => char.charCodeAt(0));
  let file = new File([bytes], "menu.xml", { type: "text/xml" });
  assert.equal(await readTextAttachmentOnce(file), xml);
  for (const _reload of [1, 2]) {
    (await openTab()).savePromptQueues(
      new Map([["chat", [{ id: "1", prompt: "read it", attachments: [], attachmentFiles: [file] }]]]),
    );
    channels.clear();
    [file] = (await restore(await openTab(), "chat"))[0].attachmentFiles!;
    assert.deepEqual(new Uint8Array(await file.arrayBuffer()), bytes);
    assert.equal(await readTextAttachmentOnce(file), xml);
  }
});

test("two tabs queueing in one chat keep their own prompts", async () => {
  const [first, second] = [await openTab(), await openTab()];
  first.savePromptQueues(queue("chat", "one"));
  second.savePromptQueues(queue("chat", "two"));
  second.savePromptQueues(new Map());
  first.savePromptQueues(queue("chat", "one"));
  channels.clear();
  assert.deepEqual(await restore(await openTab(), "chat"), [{ prompt: "one" }]);
});

test("a tab that could not answer in time learns its queue was taken, and does not save it again", async () => {
  const frozen = await openTab();
  frozen.savePromptQueues(queue("chat", "one", "two"));
  channels.clear();
  const tab = await openTab();
  assert.equal(await tab.claimPromptQueue("chat"), true);
  assert.equal(frozen.isPromptQueueTakenOver("chat"), false);
  frozen.savePromptQueues(queue("chat", "two"));
  assert.deepEqual(tab.takeClaimedPromptQueue("chat"), [{ prompt: "two" }], "one was sent meanwhile");
  assert.equal(frozen.isPromptQueueTakenOver("chat"), true);
  frozen.savePromptQueues(queue("chat", "edited"));
  assert.deepEqual(Object.keys(store), []);
  frozen.savePromptQueues(new Map());
  frozen.savePromptQueues(queue("chat", "three"));
  assert.equal(frozen.isPromptQueueTakenOver("chat"), false);
});

test("claimed prompts stay saved until they are taken", async () => {
  await leaveBehind("one");
  const tab = await openTab();
  await tab.claimPromptQueue("chat");
  tab.savePromptQueues(queue("chat", "new"));
  tab.savePromptQueues(new Map());
  assert.deepEqual(await restore(tab, "chat"), [{ prompt: "one" }]);
});

test("a queue another tab holds is neither claimed nor found", async () => {
  const holder = await openTab();
  holder.savePromptQueues(queue("chat", "one"));
  const tab = await openTab();
  assert.equal(await tab.claimPromptQueue("chat"), false);
  assert.deepEqual(await tab.findSavedPromptQueues(), []);
  assert.equal(await holder.claimPromptQueue("chat"), false);
});

for (const listening of [false, true]) {
  test(`only one of two tabs asking at once gets the queue, already listening: ${listening}`, async () => {
    await leaveBehind("one");
    const pair = [await openTab(), await openTab()];
    if (listening) await Promise.all(pair.map((tab) => tab.findSavedPromptQueues()));
    const claims = await Promise.all(pair.map((tab) => tab.claimPromptQueue("chat")));
    assert.deepEqual(claims.sort(), [false, true]);
  });
}

test("finding saved queues does not refuse a tab claiming one", async () => {
  await leaveBehind("one");
  const [finder, opener] = [await openTab(), await openTab()];
  const [found, claimed] = await Promise.all([finder.findSavedPromptQueues(), opener.claimPromptQueue("chat")]);
  assert.deepEqual([found, claimed], [["chat"], true]);
});

test("edits are saved; emptied, forgotten and unsaveable queues are removed", async () => {
  const tab = await openTab();
  tab.savePromptQueues(queue("chat", "one"));
  tab.savePromptQueues(new Map([["chat", [{ id: "one", prompt: "edited" }]]]));
  assert.match(Object.values(store)[0], /edited/);
  full = true;
  tab.savePromptQueues(queue("chat", "next"));
  assert.equal(tab.isPromptQueueTakenOver("chat"), false);
  assert.deepEqual(Object.keys(store), []);
  full = false;
  tab.savePromptQueues(queue("chat", "one"));
  tab.savePromptQueues(new Map());
  assert.deepEqual(Object.keys(store), []);
  Object.assign(store, { "unsloth_prompt_queue:t:a": "[]", "unsloth_prompt_queue:t:b": "[]", unrelated: "kept" });
  tab.forgetPromptQueues(["a"]);
  assert.deepEqual(Object.keys(store), ["unsloth_prompt_queue:t:b", "unrelated"]);
  tab.forgetPromptQueues();
  assert.deepEqual(Object.keys(store), ["unrelated"]);
});

test("unreadable saved data is ignored", async () => {
  store["unsloth_prompt_queue:t:bad"] = "{broken";
  store["unsloth_prompt_queue:t:mixed"] = JSON.stringify([null, { prompt: 1 }, { prompt: "ok" }]);
  const tab = await openTab();
  assert.deepEqual(await restore(tab, "bad"), []);
  assert.equal((await restore(tab, "mixed")).length, 1);
});
