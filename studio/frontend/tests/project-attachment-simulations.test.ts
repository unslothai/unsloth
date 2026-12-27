// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

const { storage } = installLocalStorageFake();
const events = new EventTarget();
Object.assign(globalThis, {
  window: Object.assign(events, { localStorage: storage, location: { protocol: "http:" } }),
});
registerStoreStubResolver();

const rag = await import("../src/features/rag/api/rag-api.ts");
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");

test("a project with no work in flight does not gate a send", () => {
  assert.equal(rag.projectWorkCount("p-idle"), 0);
});

test("local work is counted while it runs and released when it ends", () => {
  rag.noteProjectWork("p-local", 1);
  assert.equal(rag.projectWorkCount("p-local"), 1);
  rag.noteProjectWork("p-local", 1);
  assert.equal(rag.projectWorkCount("p-local"), 2, "two uploads are two operations");
  rag.noteProjectWork("p-local", -1);
  rag.noteProjectWork("p-local", -1);
  assert.equal(rag.projectWorkCount("p-local"), 0, "the gate must open again");
});

test("an over-release cannot drive the count negative and mask real work", () => {
  rag.noteProjectWork("p-neg", -5);
  assert.equal(rag.projectWorkCount("p-neg"), 0);
  rag.noteProjectWork("p-neg", 1);
  assert.equal(rag.projectWorkCount("p-neg"), 1, "a stale release must not owe credit");
  rag.noteProjectWork("p-neg", -1);
});

test("one project's work does not gate another", () => {
  rag.noteProjectWork("p-a", 1);
  assert.equal(rag.projectWorkCount("p-b"), 0);
  rag.noteProjectWork("p-a", -1);
});

test("the client error test only fires on an answered 4xx", () => {
  assert.equal(rag.isRagClientError(rag.ragError(404, { detail: "Project not found" })), true);
  assert.equal(rag.isRagClientError(rag.ragError(403, null)), true);
  assert.equal(rag.isRagClientError(rag.ragError(429, null)), false, "rate limiting is transient");
  assert.equal(rag.isRagClientError(rag.ragError(503, null)), false);
  assert.equal(rag.isRagClientError(rag.ragError(500, null)), false);
  assert.equal(rag.isRagClientError(new TypeError("Failed to fetch")), false,
    "a network failure is not an answer");
  assert.equal(rag.isRagClientError(null), false);
  assert.equal(rag.isRagClientError(undefined), false);
});

test("the error still reads as the message a toast would show", () => {
  const err = rag.ragError(404, { detail: "Project not found" });
  assert.equal(err.message, "Project not found");
  assert.equal(err.status, 404);
  assert.ok(err instanceof Error);
});

const { DEFAULT_PROJECT_ATTACHMENT_TARGET, normalizeProjectAttachmentTarget } =
  await import("../src/features/chat/utils/project-attachment-target.ts");

// Driven directly; the store drags in the whole app graph.
async function targetForStoredValue(value: string | null): Promise<string> {
  return normalizeProjectAttachmentTarget(value);
}

test("an install that has never chosen gets the shipped default", async () => {
  assert.equal(await targetForStoredValue(null), DEFAULT_PROJECT_ATTACHMENT_TARGET);
  assert.equal(DEFAULT_PROJECT_ATTACHMENT_TARGET, "project");
});

test("both real values round-trip", async () => {
  assert.equal(await targetForStoredValue("project"), "project");
  assert.equal(await targetForStoredValue("thread"), "thread");
});

test("a value from a later build falls to the chat, never to sharing", async () => {
  assert.equal(await targetForStoredValue("kb"), "thread");
  assert.equal(await targetForStoredValue("everyone"), "thread");
});

test("corrupt storage never produces an invalid target", async () => {
  for (const value of ["", " ", "null", "undefined", "0", "[object Object]", "PROJECT"]) {
    const got = await targetForStoredValue(value);
    assert.ok(got === "project" || got === "thread", `${JSON.stringify(value)} produced ${got}`);
  }
});

// Kept as the contract the backend's _resolve_scope is tested against.
function ragScope(opts: {
  ragEnabled: boolean;
  kbId?: string | null;
  threadId?: string | null;
  projectRagEnabled?: boolean;
  projectId?: string | null;
}): Record<string, string> {
  const { ragEnabled, kbId, threadId, projectRagEnabled, projectId } = opts;
  return {
    ...(ragEnabled && kbId
      ? { kb_id: kbId }
      : ragEnabled && threadId
        ? { thread_id: threadId }
        : {}),
    ...(projectRagEnabled && projectId ? { project_id: projectId } : {}),
  };
}

test("a chat with no project is scoped exactly as before", () => {
  assert.deepEqual(ragScope({ ragEnabled: true, threadId: "T" }), { thread_id: "T" });
  assert.deepEqual(ragScope({ ragEnabled: false, threadId: "T" }), {});
});

test("a project chat retrieves the project even with the pill off", () => {
  assert.deepEqual(
    ragScope({ ragEnabled: false, threadId: "T", projectRagEnabled: true, projectId: "P" }),
    { project_id: "P" },
  );
});

test("a project chat with the pill on retrieves both", () => {
  assert.deepEqual(
    ragScope({ ragEnabled: true, threadId: "T", projectRagEnabled: true, projectId: "P" }),
    { thread_id: "T", project_id: "P" },
  );
});

// #9485: picking a knowledge base in a project chat must not drop the project's sources.
test("a knowledge base replaces the thread but keeps the project", () => {
  assert.deepEqual(
    ragScope({ ragEnabled: true, kbId: "K", threadId: "T", projectRagEnabled: true, projectId: "P" }),
    { kb_id: "K", project_id: "P" },
  );
  assert.deepEqual(ragScope({ ragEnabled: true, kbId: "K", threadId: "T" }), { kb_id: "K" });
});

function stubFetch(handler: (url: string) => { status: number; body: unknown }) {
  const urls: string[] = [];
  setAuthFetchHandler((input: string) => {
    urls.push(input);
    const { status, body } = handler(input);
    return {
      ok: status >= 200 && status < 300,
      status,
      json: async () => body,
    } as Response;
  });
  return { urls, restore: () => setAuthFetchHandler(null) };
}

test("a cancelled folder job immediately releases the project gate", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const fetched = stubFetch(() => ({
    status: 200,
    body: { id: "job-cancelled", linkedFolderId: "folder", status: "cancelled", error: null },
  }));
  try {
    rag.watchProjectFolderJob("p-folder-cancelled", "job-cancelled");
    for (let tick = 0; tick < 10; tick += 1) await Promise.resolve();
    assert.equal(rag.projectWorkCount("p-folder-cancelled"), 0);
    assert.equal(fetched.urls.length, 1);
  } finally {
    fetched.restore();
  }
});

// A watcher can outlive its deleted job; retrying the 404 gates the composer for a minute.
test("a folder job that no longer exists releases the gate at once", async () => {
  const fetched = stubFetch(() => ({ status: 404, body: { detail: "Job not found" } }));
  try {
    rag.watchProjectFolderJob("p-folder-404", "job-gone");
    assert.equal(rag.projectWorkCount("p-folder-404"), 1, "the lease is taken up front");
    for (let tick = 0; tick < 10; tick += 1) await Promise.resolve();
    assert.equal(rag.projectWorkCount("p-folder-404"), 0, "a send must not wait out the retries");
    assert.equal(fetched.urls.length, 1, "and it must not keep polling a deleted job");
  } finally {
    fetched.restore();
  }
});

// The backend enqueues folder syncs on a timer with no frontend event.
test("a project can be looked at again for jobs that start later", async () => {
  const fetched = stubFetch(() => ({ status: 200, body: { linkedFolders: [] } }));
  const realNow = Date.now;
  let clock = realNow();
  Date.now = () => clock;
  try {
    await rag.reconcileProjectFolderJobs("p-folder-again");
    assert.equal(fetched.urls.length, 1);
    await rag.reconcileProjectFolderJobs("p-folder-again");
    assert.equal(fetched.urls.length, 1, "two bars must not double every open");
    clock += 60_000;
    await rag.reconcileProjectFolderJobs("p-folder-again");
    assert.equal(fetched.urls.length, 2, "a periodic look has to reach the backend");
  } finally {
    Date.now = realNow;
    fetched.restore();
  }
});

test("a failed look leaves the project open to the next one", async () => {
  let fail = true;
  const fetched = stubFetch(() => (fail ? { status: 503, body: null } : { status: 200, body: { linkedFolders: [] } }));
  try {
    await rag.reconcileProjectFolderJobs("p-folder-retry");
    assert.equal(fetched.urls.length, 1);
    fail = false;
    await rag.reconcileProjectFolderJobs("p-folder-retry");
    assert.equal(fetched.urls.length, 2, "the retry must not be rate limited out");
  } finally {
    fetched.restore();
  }
});

const settle = async () => {
  for (let tick = 0; tick < 20; tick += 1) await Promise.resolve();
};

function stubPass(lastSyncedAt: string | null, jobId: string) {
  const job: Record<string, unknown> = {
    id: jobId, linkedFolderId: "folder", status: "running", background: true, discoveredFiles: 0, syncedFiles: 0,
  };
  const fetched = stubFetch((url) => ({
    status: 200,
    body: url.includes("linked-folder-jobs")
      ? { ...job }
      : { linkedFolders: [{ id: "folder", lastSyncedAt, activeJobId: jobId }] },
  }));
  return { job, restore: fetched.restore };
}

// The backend rescans every folder each 30 s; a slow rescan used to hold every message (#26520).
test("a timed rescan holds the composer only while it has files left", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { job, restore } = stubPass("2026-12-25T00:00:00Z", "job-timed");
  const tick = async () => {
    t.mock.timers.tick(3000);
    await settle();
  };
  try {
    await rag.reconcileProjectFolderJobs("p-timed");
    await settle();
    assert.equal(rag.projectWorkCount("p-timed"), 0, "the scan itself holds nothing");
    Object.assign(job, { discoveredFiles: 10, syncedFiles: 8 });
    await tick();
    assert.equal(rag.projectWorkCount("p-timed"), 1, "new files are being indexed");
    await tick();
    assert.equal(rag.projectWorkCount("p-timed"), 1, "and count once");
    job.syncedFiles = 10;
    await tick();
    assert.equal(rag.projectWorkCount("p-timed"), 0);
    job.status = "completed";
    await tick();
    assert.equal(rag.projectWorkCount("p-timed"), 0);
  } finally {
    restore();
  }
});

test("a folder's first pass holds the composer from its scan to its end", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { job, restore } = stubPass(null, "job-first");
  try {
    await rag.reconcileProjectFolderJobs("p-first");
    await settle();
    assert.equal(rag.projectWorkCount("p-first"), 1);
    job.status = "failed";
    t.mock.timers.tick(3000);
    await settle();
    assert.equal(rag.projectWorkCount("p-first"), 0);
  } finally {
    restore();
  }
});

test("a sync the user asks for holds even when a timed rescan is already running", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { job, restore } = stubPass("2026-12-25T00:00:00Z", "job-joined");
  try {
    await rag.reconcileProjectFolderJobs("p-joined");
    await settle();
    assert.equal(rag.projectWorkCount("p-joined"), 0);
    rag.watchProjectFolderJob("p-joined", "job-joined");
    assert.equal(rag.projectWorkCount("p-joined"), 1);
    t.mock.timers.tick(3000);
    await settle();
    assert.equal(rag.projectWorkCount("p-joined"), 1, "the next read must not release it");
    job.status = "completed";
    t.mock.timers.tick(3000);
    await settle();
    assert.equal(rag.projectWorkCount("p-joined"), 0);
  } finally {
    restore();
  }
});

test("a sync the user started holds through its scan when found after a reload", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { job, restore } = stubPass("2026-12-25T00:00:00Z", "job-manual");
  job.background = false;
  try {
    await rag.reconcileProjectFolderJobs("p-manual");
    await settle();
    assert.equal(rag.projectWorkCount("p-manual"), 1);
    job.status = "completed";
    t.mock.timers.tick(3000);
    await settle();
    assert.equal(rag.projectWorkCount("p-manual"), 0);
  } finally {
    restore();
  }
});

test("the first look holds until the pass it found says what is left", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let answer!: () => void;
  const answered = new Promise<void>((done) => { answer = done; });
  let status = "running";
  setAuthFetchHandler(async (input: string) => {
    const isJob = input.includes("linked-folder-jobs");
    if (isJob) await answered;
    const body = isJob
      ? { id: "job-slow", linkedFolderId: "folder", status, background: true, discoveredFiles: 3, syncedFiles: 3 }
      : { linkedFolders: [{ id: "folder", lastSyncedAt: "2026-12-25T00:00:00Z", activeJobId: "job-slow" }] };
    return { ok: true, status: 200, json: async () => body } as Response;
  });
  try {
    await rag.reconcileProjectFolderJobs("p-slow");
    await settle();
    assert.equal(rag.projectWorkCount("p-slow"), 1, "the pass may have files left");
    answer();
    await settle();
    assert.equal(rag.projectWorkCount("p-slow"), 0, "it has none");
    status = "completed";
    t.mock.timers.tick(3000);
    await settle();
  } finally {
    setAuthFetchHandler(null);
  }
});

for (const [stage, afterList] of [["its list", false], ["the pass's first status", true]] as const) {
  test(`opening a project while a quiet look awaits ${stage} still holds`, async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const project = `p-behind-${afterList}`;
    let answerList!: () => void;
    let answerJob!: () => void;
    const list = new Promise<void>((done) => { answerList = done; });
    const read = new Promise<void>((done) => { answerJob = done; });
    let status = "running";
    setAuthFetchHandler(async (input: string) => {
      const isJob = input.includes("linked-folder-jobs");
      await (isJob ? read : list);
      const body = isJob
        ? { id: project, linkedFolderId: "folder", status, background: true, discoveredFiles: 3, syncedFiles: 3 }
        : { linkedFolders: [{ id: "folder", lastSyncedAt: "2026-12-25T00:00:00Z", activeJobId: project }] };
      return { ok: true, status: 200, json: async () => body } as Response;
    });
    try {
      const quiet = rag.reconcileProjectFolderJobs(project, { quiet: true });
      if (afterList) {
        answerList();
        await quiet;
      }
      assert.equal(rag.projectWorkCount(project), 0);
      const opened = rag.reconcileProjectFolderJobs(project);
      assert.equal(rag.projectWorkCount(project), 1);
      answerList();
      await opened;
      await settle();
      assert.equal(rag.projectWorkCount(project), 1, "the pass has not said what is left");
      answerJob();
      await settle();
      assert.equal(rag.projectWorkCount(project), 0);
      status = "completed";
      t.mock.timers.tick(3000);
      await settle();
    } finally {
      setAuthFetchHandler(null);
    }
  });
}

test("sources indexed by a rescan are visible to the send it releases", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const job = { id: "job-fresh", linkedFolderId: "folder", status: "running", background: true, discoveredFiles: 1, syncedFiles: 0 };
  let documents: unknown[] = [];
  const fetched = stubFetch((url) => ({
    status: 200,
    body: url.includes("linked-folder-jobs")
      ? { ...job }
      : url.includes("/documents")
        ? { documents }
        : { linkedFolders: [{ id: "folder", lastSyncedAt: "2026-12-25T00:00:00Z", activeJobId: "job-fresh" }] },
  }));
  try {
    assert.equal(await rag.projectHasSources("p-fresh"), false);
    await rag.reconcileProjectFolderJobs("p-fresh");
    await settle();
    assert.equal(rag.projectWorkCount("p-fresh"), 1);
    documents = [{ id: "d1", status: "completed" }];
    job.syncedFiles = 1;
    t.mock.timers.tick(3000);
    await settle();
    assert.equal(rag.projectWorkCount("p-fresh"), 0, "released while the pass still runs");
    assert.equal(await rag.projectHasSources("p-fresh"), true, "not the cached answer");
    job.status = "completed";
    t.mock.timers.tick(3000);
    await settle();
  } finally {
    fetched.restore();
  }
});

test("sources a quiet look finds already indexed are visible to the next send", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const job = {
    id: "job-done-early", linkedFolderId: "folder", status: "running", background: true,
    discoveredFiles: 1, syncedFiles: 1, indexedFiles: 1,
  };
  let lists = 0;
  let has = false;
  const fetched = stubFetch((url) => {
    if (url.includes("linked-folder-jobs")) return { status: 200, body: { ...job } };
    if (url.includes("/documents")) {
      lists += 1;
      return { status: 200, body: { documents: has ? [{ id: "d1", status: "completed" }] : [] } };
    }
    return {
      status: 200,
      body: { linkedFolders: [{ id: "folder", lastSyncedAt: "2026-12-25T00:00:00Z", activeJobId: "job-done-early" }] },
    };
  });
  try {
    assert.equal(await rag.projectHasSources("p-early"), false);
    has = true;
    await rag.reconcileProjectFolderJobs("p-early", { quiet: true });
    await settle();
    assert.equal(rag.projectWorkCount("p-early"), 0, "nothing is left to wait for");
    assert.equal(await rag.projectHasSources("p-early"), true);
    assert.equal(lists, 2);
    t.mock.timers.tick(3000);
    await settle();
    await rag.projectHasSources("p-early");
    assert.equal(lists, 2);
    job.status = "completed";
    t.mock.timers.tick(3000);
    await settle();
  } finally {
    fetched.restore();
  }
});

for (const [ending, indexedFiles, reloads] of [["changed nothing", 0, 0], ["indexed a file", 1, 1]] as const) {
  test(`a timed rescan that ${ending} reloads the list ${reloads} times`, async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const project = `p-end-${indexedFiles}`;
    const { job, restore } = stubPass("2026-12-25T00:00:00Z", project);
    let announced = 0;
    const count = (event: Event) => {
      if ((event as CustomEvent<{ projectId?: string }>).detail?.projectId === project) announced += 1;
    };
    window.addEventListener(rag.PROJECT_SOURCES_CHANGED_EVENT, count);
    try {
      await rag.reconcileProjectFolderJobs(project, { quiet: true });
      await settle();
      Object.assign(job, { status: "failed", indexedFiles, removedFiles: 0, renamedFiles: 0 });
      t.mock.timers.tick(3000);
      await settle();
      assert.equal(announced, reloads);
      assert.equal(rag.projectWorkCount(project), 0);
    } finally {
      window.removeEventListener(rag.PROJECT_SOURCES_CHANGED_EVENT, count);
      restore();
    }
  });
}

test("an older backend that does not say who started a job still holds a running pass", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { job, restore } = stubPass("2026-12-25T00:00:00Z", "job-old");
  delete job.background;
  try {
    await rag.reconcileProjectFolderJobs("p-old");
    await settle();
    assert.equal(rag.projectWorkCount("p-old"), 1);
    job.status = "completed";
    t.mock.timers.tick(3000);
    await settle();
    assert.equal(rag.projectWorkCount("p-old"), 0);
  } finally {
    restore();
  }
});

test("the first look for folder jobs gates the composer while it runs, a repeat does not", async () => {
  let release!: () => void;
  const answered = new Promise<void>((done) => { release = done; });
  const urls: string[] = [];
  setAuthFetchHandler(async (input: string) => {
    urls.push(input);
    await answered;
    return { ok: true, status: 200, json: async () => ({ linkedFolders: [] }) } as Response;
  });
  const realNow = Date.now;
  let clock = realNow();
  Date.now = () => clock;
  try {
    const looking = rag.reconcileProjectFolderJobs("p-folder-gate");
    assert.equal(rag.projectWorkCount("p-folder-gate"), 1, "a send must wait for the answer");
    release();
    await looking;
    assert.equal(rag.projectWorkCount("p-folder-gate"), 0, "and must not wait past it");
    clock += 60_000;
    const repeat = rag.reconcileProjectFolderJobs("p-folder-gate", { quiet: true });
    assert.equal(rag.projectWorkCount("p-folder-gate"), 0, "a slow repeat must not hold a send");
    await repeat;
    assert.equal(urls.length, 2);
    assert.equal(rag.projectWorkCount("p-folder-gate"), 0);
  } finally {
    Date.now = realNow;
    setAuthFetchHandler(null);
  }
});
