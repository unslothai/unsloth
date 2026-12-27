// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { afterEach, test } from "node:test";
import { readTextAttachmentOnce } from "../src/features/chat/text-attachment-accept.ts";
import { createPastedTextFile, isPastedTextFile } from "../src/features/chat/utils/pasted-text.ts";
import { projectPlaceOf, withProjectPlace } from "../src/features/chat/utils/project-files.ts";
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
let quota = Number.POSITIVE_INFINITY;
const store: Record<string, string> = Object.create({
  getItem: (key: string) => store[key] ?? null,
  setItem: (key: string, value: string) => {
    if (full || value.length > quota) throw new Error("full");
    store[key] = value;
  },
  removeItem: (key: string) => delete store[key],
});
Object.assign(globalThis, { window: { localStorage: store }, BroadcastChannel: FakeChannel });

type Row = { key: string; savedAt: number };
const rows = new Map<string, Row>();
/** The database all tabs share; each call lands a little later, as in IndexedDB. */
class FakeDexie {
  drafts = {
    get: async (key: string) => (await landed(), rows.get(key)),
    put: async (row: Row) => (await landed(), void rows.set(row.key, row)),
    delete: async (key: string) => (await landed(), void rows.delete(key)),
    bulkDelete: async (keys: string[]) => (await landed(), keys.forEach((key) => rows.delete(key))),
    orderBy: () => ({ reverse: () => ({ primaryKeys: async () => (await landed(), [...rows.keys()].reverse()) }) }),
    where: () => ({
      below: (limit: number) => ({
        primaryKeys: async () => (
          await landed(), [...rows.values()].filter(({ savedAt }) => savedAt < limit).map(({ key }) => key)
        ),
      }),
    }),
  };
  version = () => ({ stores: () => undefined });
}
let calls = 0;
const landed = () => ((calls += 1), new Promise((resolve) => setTimeout(resolve, 1)));
/** No database call for 150 ms: a fixed wait is too short where a 1 ms timer takes 16 ms (Windows). */
const settled = async () => {
  for (let seen = -1; seen !== calls; ) {
    seen = calls;
    await new Promise((resolve) => setTimeout(resolve, 150));
  }
};
const fileKeys = () => [...rows.keys()];
const copySavedFiles = () => {
  for (const row of rows.values() as Iterable<Row & { files: { file: File }[] }>) {
    for (const saved of row.files) saved.file = new File([saved.file], saved.file.name, saved.file);
  }
};
Object.assign(globalThis, { FakeDexie });
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === "dexie") {
      return { url: "data:text/javascript,export default globalThis.FakeDexie", shortCircuit: true };
    }
    const resolved = next(specifier, context);
    const tab = context.parentURL?.match(/\?tab=\d+$/)?.[0];
    return tab && resolved.url.endsWith("/draft-files.ts") ? { ...resolved, url: resolved.url + tab } : resolved;
  },
});

let tabs = 0;
/** A fresh module instance, with its own draft file cache, is a separate tab. */
const openTab = (): Promise<typeof import("../src/features/chat/utils/prompt-queue-storage.ts")> =>
  import(`../src/features/chat/utils/prompt-queue-storage.ts?tab=${(tabs += 1)}`);
const draftFilesOf = (tab: number): Promise<typeof import("../src/features/chat/utils/draft-files.ts")> =>
  import(`../src/features/chat/utils/draft-files.ts?tab=${tab}`);
const queue = (threadId: string, ...prompts: string[]) =>
  new Map([[threadId, prompts.map((prompt) => ({ id: prompt, prompt }))]]);
async function restore(tab: Awaited<ReturnType<typeof openTab>>, threadId: string) {
  return (await tab.claimPromptQueue(threadId))?.() ?? [];
}
async function leaveBehind(...prompts: string[]) {
  (await openTab()).savePromptQueues(queue("chat", ...prompts));
  channels.clear();
}

afterEach(() => {
  full = false;
  quota = Number.POSITIVE_INFINITY;
  channels.clear();
  rows.clear();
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
    assert.equal(await tab.claimPromptQueue("other"), null);
    items = claims[0]!();
    assert.deepEqual(claims[1]!(), []);
    assert.deepEqual([items.length, items[0].prompt, items[0].attachments], [1, "one", attachments]);
    const [restored] = items[0].attachmentFiles!;
    assert.deepEqual([restored.name, restored.type, await restored.text()], ["notes.csv", "text/csv", "a,b"]);
    assert.deepEqual(Object.keys(store), []);
  }
});

test("a photo is saved as soon as it is queued, and again once it is read", async () => {
  const file = new File(["pixels"], "cat.jpg", { type: "image/jpeg" });
  Object.assign(globalThis, {
    FileReader: class {
      static LOADING = 1;
      readyState = 2;
      result = "";
      onload = () => undefined;
      readAsDataURL(blob: File) {
        void blob.text().then((text) => ((this.result = `data:${blob.type};base64,${btoa(text)}`), this.onload()));
      }
    },
  });
  for (const content of [[], [{ type: "image", mcpToolOnly: true, image: `data:image/jpeg;base64,${btoa("pixels")}` }]]) {
    const old = await openTab();
    const item = { id: "photo", prompt: "What is this?", attachmentFiles: [file] };
    old.savePromptQueues(new Map([["chat", [{ ...item, attachments: [{ id: "a", content: [] }] as never }]]]));
    await settled();
    old.savePromptQueues(new Map([["chat", [{ ...item, attachments: [{ id: "a", content }] as never }]]]));
    await settled();
    channels.clear();
    const { files } = rows.get("queued:photo") as unknown as { files: { file: File }[] };
    assert.doesNotMatch(await files.at(-1)!.file.text(), /base64/, "the photo is stored once");
    const [restored] = await restore(await openTab(), "chat");
    assert.deepEqual([restored.prompt, restored.attachments![0].content], ["What is this?", content]);
    assert.equal(await restored.attachmentFiles![0].text(), "pixels");
    await settled();
  }
});

test("a queued document at the draft limit keeps its metadata and any accompanying file", async () => {
  const archive = new File(["zip"], "project.zip");
  Object.defineProperty(archive, "size", { value: 200 * 1024 * 1024 });
  for (const attachmentFiles of [[archive], [archive, new File(["hello"], "notes.txt")]]) {
    const attachments = attachmentFiles.map(({ name }) => ({ name, content: [] })) as never;
    const item = { id: "large", prompt: "Review", attachments, attachmentFiles };
    (await openTab()).savePromptQueues(new Map([["chat", [item]]]));
    await settled();
    channels.clear();
    const [restored] = await restore(await openTab(), "chat");
    assert.deepEqual(restored.attachments, attachments);
    assert.deepEqual(restored.attachmentFiles?.map((file) => file.name), attachmentFiles.map((file) => file.name));
    await settled();
  }
});

test("a paste queued with a photo is still a paste when a reload cuts the read short", async () => {
  const attachmentFiles = [new File(["pixels"], "cat.jpg", { type: "image/jpeg" }), createPastedTextFile("A long pasted log")];
  const attachments = attachmentFiles.map(({ name }) => ({ name, content: [] })) as never;
  (await openTab()).savePromptQueues(new Map([["chat", [{ id: "mixed", prompt: "Compare", attachments, attachmentFiles }]]]));
  await settled();
  channels.clear();
  const [restored] = await restore(await openTab(), "chat");
  assert.deepEqual(restored.attachmentFiles!.map(isPastedTextFile), [false, true]);
  assert.equal(await restored.attachmentFiles![1].text(), "A long pasted log");
});

test("an unsent project file keeps its place after a reload, and in a new worktree", async () => {
  const place = { sessionId: "project-shop", file: "website/menu/index.html" };
  const picked = (text: string) => withProjectPlace(new File([text], "index.html", { type: "text/html" }), place);
  const small = picked("<p>hi</p>");
  await readTextAttachmentOnce(small);
  for (const file of [small, picked("unread, so it goes to the file store")]) {
    const attachments = [{ id: "a", name: file.name }] as never;
    (await openTab()).savePromptQueues(new Map([["chat", [{ id: "1", prompt: "change it", attachments, attachmentFiles: [file] }]]]));
    await settled();
    copySavedFiles();
    channels.clear();
    const [{ attachmentFiles }] = await restore(await openTab(), "chat");
    assert.deepEqual(projectPlaceOf(attachmentFiles![0]), place);
  }

  const before = await draftFilesOf(901);
  await before.keepDraftFiles("chat-draft:new", [small]);
  copySavedFiles();
  assert.deepEqual(projectPlaceOf((await (await draftFilesOf(902)).draftFiles("chat-draft:new"))[0]), place);
  before.moveDraftFiles([small], "project-shop", "project-shop-fix");
  await settled();
  copySavedFiles();
  const [moved] = await (await draftFilesOf(903)).draftFiles("chat-draft:new");
  assert.deepEqual(projectPlaceOf(moved), { ...place, sessionId: "project-shop-fix" });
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

async function queued(id: string, prompt: string, file: File, pasted?: string) {
  await readTextAttachmentOnce(file, pasted);
  const attachments = [{ id: "a", name: file.name, content: [{ type: "text", text: "sent as this" }] }] as never;
  return { id, prompt, attachments, attachmentFiles: [file] };
}
const storedIds = () =>
  Object.values(store).flatMap((value) =>
    JSON.parse(value).flatMap((item: { storedFiles?: { id: string } }) => item.storedFiles?.id ?? []),
  );

test("a file too large for localStorage comes back with the prompts around it, reload after reload", async () => {
  quota = 5_000_000;
  const text = "a log line\n".repeat(300_000);
  let item = await queued("big-0", "what failed", new File([text], "server.log", { type: "text/plain" }));
  for (const reload of [1, 2]) {
    const old = await openTab();
    old.savePromptQueues(new Map([["chat", [{ id: "x", prompt: "before" }, item, { id: "y", prompt: "after" }]]]));
    assert.ok(Object.values(store)[0].length < 1000);
    await settled();
    channels.clear();
    const tab = await openTab();
    const prompts = await restore(tab, "chat");
    assert.deepEqual(prompts.map(({ prompt }) => prompt), ["before", "what failed", "after"]);
    assert.deepEqual(prompts[1].attachments, item.attachments);
    assert.equal(await prompts[1].attachmentFiles![0].text(), text);
    await settled();
    assert.deepEqual(fileKeys(), [], "the taken copy is gone");
    item = { ...item, ...prompts[1], id: `big-${reload}` } as typeof item;
  }
});

test("small files move out of a localStorage that is full, and a paste stays a paste", async () => {
  quota = 300;
  const text = "pasted ".repeat(50);
  const old = await openTab();
  old.savePromptQueues(new Map([["chat", [await queued("paste", "sum up", createPastedTextFile(text), text)]]]));
  assert.deepEqual(storedIds(), ["paste"]);
  await settled();
  channels.clear();
  const [{ attachmentFiles }] = await restore(await openTab(), "chat");
  assert.deepEqual([isPastedTextFile(attachmentFiles![0]), await attachmentFiles![0].text()], [true, text]);
});

test("a stored file that is gone is named, and its prompt text still comes back", async () => {
  (await openTab()).savePromptQueues(
    new Map([["chat", [await queued("gone", "read it", new File(["x".repeat(200_000)], "server.log"))]]]),
  );
  await settled();
  channels.clear();
  rows.clear();
  assert.deepEqual(await restore(await openTab(), "chat"), [{ prompt: "read it", lostFiles: ["server.log"] }]);
});

const large = (id: string, size = 200_000) => queued(id, id, new File([id.padEnd(size, ".")], `${id}.log`));

test("stored files go with their prompt when it is sent, removed or its chat is deleted", async () => {
  const [sent, waiting] = [await large("sent"), await large("waiting")];
  const tab = await openTab();
  tab.savePromptQueues(new Map([["chat", [sent, waiting]]]));
  await settled();
  assert.deepEqual(fileKeys(), ["queued:sent", "queued:waiting"]);
  // The send prepared the files already and then failed: the stored copy still serves.
  const prepared = { ...waiting, prompt: "edited", attachmentFiles: undefined };
  tab.savePromptQueues(new Map([["chat", [prepared]]]));
  await settled();
  assert.deepEqual([fileKeys(), storedIds()], [["queued:waiting"], ["waiting"]]);
  channels.clear();
  (await openTab()).forgetPromptQueues(["chat"]);
  await settled();
  assert.deepEqual([fileKeys(), Object.keys(store)], [[], []]);
});

test("a prompt sent while the files are still being written leaves no file behind", async () => {
  const items = [await large("one"), await large("two")];
  const tab = await openTab();
  tab.savePromptQueues(new Map([["chat", items]]));
  await landed();
  tab.savePromptQueues(new Map([["chat", items.slice(1)]]));
  await settled();
  assert.deepEqual(fileKeys(), ["queued:two"]);
});

test("a chat deleted in another tab while its files are being written leaves none behind", async () => {
  const [owner, other] = [await openTab(), await openTab()];
  owner.savePromptQueues(new Map([["chat", [await large("one"), await large("two"), await large("three")]]]));
  other.forgetPromptQueues(["chat"]);
  await settled();
  assert.deepEqual([fileKeys(), Object.keys(store)], [[], []]);
});

test("files that no saved queue names are removed at the next start, newer and used ones are not", async () => {
  (await openTab()).savePromptQueues(new Map([["chat", [await large("used")]]]));
  await settled();
  rows.get("queued:used")!.savedAt = 0;
  for (const [key, savedAt] of [["queued:orphan", 0], ["queued:new", Date.now()], ["draft", 0]] as const) {
    rows.set(key, { key, savedAt });
  }
  await (await openTab()).findSavedPromptQueues();
  await settled();
  assert.deepEqual(fileKeys(), ["queued:used", "queued:new", "draft"]);
});

test("a queue localStorage cannot even refer to leaves no file behind", async () => {
  quota = 10;
  (await openTab()).savePromptQueues(new Map([["chat", [await large("one")]]]));
  await settled();
  assert.deepEqual([fileKeys(), Object.keys(store)], [[], []]);
});

test("a long queue with files pushes out neither an unsent draft nor its own files", async () => {
  const tab = await openTab();
  await (await draftFilesOf(tabs)).keepDraftFiles("draft", [new File(["kept"], "draft.txt")]);
  const items = await Promise.all(Array.from({ length: 22 }, (_, index) => large(`${index}`, 100_001)));
  tab.savePromptQueues(new Map([["chat", items]]));
  await settled();
  await settled();
  assert.equal(fileKeys().length, 23);
  assert.ok(rows.has("draft"));
});

test("a claim made before a file landed does not hide it from the next one", async () => {
  const item = await large("late");
  (await openTab()).savePromptQueues(new Map([["chat", [item]]]));
  channels.clear();
  await settled();
  const row = rows.get("queued:late")!;
  rows.clear();
  const tab = await openTab();
  await tab.claimPromptQueue("chat");
  rows.set(row.key, row);
  assert.equal((await restore(tab, "chat"))[0].attachmentFiles![0].size, 200_000);
  await settled();
  assert.deepEqual(fileKeys(), []);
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
  const take = await tab.claimPromptQueue("chat");
  assert.equal(frozen.isPromptQueueTakenOver("chat"), false);
  frozen.savePromptQueues(queue("chat", "two"));
  assert.deepEqual(take!(), [{ prompt: "two" }], "one was sent meanwhile");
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
  assert.equal(await tab.claimPromptQueue("chat"), null);
  assert.deepEqual(await tab.findSavedPromptQueues(), []);
  assert.equal(await holder.claimPromptQueue("chat"), null);
});

for (const listening of [false, true]) {
  test(`only one of two tabs asking at once gets the queue, already listening: ${listening}`, async () => {
    await leaveBehind("one");
    const pair = [await openTab(), await openTab()];
    if (listening) await Promise.all(pair.map((tab) => tab.findSavedPromptQueues()));
    const claims = await Promise.all(pair.map((tab) => tab.claimPromptQueue("chat")));
    assert.equal(claims.filter(Boolean).length, 1);
  });
}

test("finding saved queues does not refuse a tab claiming one", async () => {
  await leaveBehind("one");
  const [finder, opener] = [await openTab(), await openTab()];
  const [found, claimed] = await Promise.all([finder.findSavedPromptQueues(), opener.claimPromptQueue("chat")]);
  assert.deepEqual([found, claimed?.()], [["chat"], [{ prompt: "one" }]]);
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
