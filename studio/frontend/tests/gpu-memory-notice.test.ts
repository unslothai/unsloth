// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { en } from "../src/i18n/locales/en.ts";
import {
  FIRST_CHECK_MS,
  NEXT_CHECK_MS,
  type SqueezeCause,
  type SqueezeStatus,
  reloadsTheSlowModel,
  watchGpuMemory,
} from "../src/features/chat/lib/gpu-memory-notice.ts";

type Listener = (state: { runningByThreadId: Record<string, boolean> }) => void;

function setup(t: test.TestContext, answer: () => SqueezeStatus) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let state = { runningByThreadId: {} as Record<string, boolean> };
  const listeners = new Set<Listener>();
  const seen = { asked: 0, told: 0 };
  const causes: SqueezeCause[] = [];
  const stop = watchGpuMemory(
    {
      getState: () => state,
      subscribe: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    },
    async () => {
      seen.asked += 1;
      return answer();
    },
    (cause) => {
      seen.told += 1;
      causes.push(cause);
    },
  );
  const settle = async () => {
    for (let i = 0; i < 5; i += 1) await Promise.resolve();
  };
  return {
    seen,
    causes,
    stop,
    async run(on: boolean) {
      state = { runningByThreadId: { a: on } };
      for (const listener of listeners) listener(state);
      await settle();
    },
    async wait(ms: number) {
      t.mock.timers.tick(ms);
      await settle();
    },
  };
}

test("a squeezed model is told once, during the reply that is slow", async (t) => {
  let squeezed = false;
  const chat = setup(t, () => ({ active_model: "m", gpu_memory_squeezed: squeezed }));
  await chat.run(true);
  await chat.wait(FIRST_CHECK_MS - 1);
  assert.deepEqual(chat.seen, { asked: 0, told: 0 });
  await chat.wait(1);
  assert.deepEqual(chat.seen, { asked: 1, told: 0 });
  squeezed = true;
  await chat.wait(NEXT_CHECK_MS);
  assert.equal(chat.seen.told, 1);
  await chat.wait(NEXT_CHECK_MS);
  await chat.run(false);
  await chat.run(true);
  await chat.wait(FIRST_CHECK_MS);
  assert.equal(chat.seen.told, 1);
});

test("a squeeze that comes back after the memory was free is told again", async (t) => {
  let squeezed = true;
  const chat = setup(t, () => ({ active_model: "m", gpu_memory_squeezed: squeezed }));
  const reply = async () => {
    await chat.run(true);
    await chat.run(false);
  };
  await reply();
  squeezed = false;
  await reply();
  assert.equal(chat.seen.told, 1);
  squeezed = true;
  await reply();
  await reply();
  assert.equal(chat.seen.told, 2);
});

test("memory that was free only between two replies counts", async (t) => {
  let squeezed = true;
  const chat = setup(t, () => ({ active_model: "m", gpu_memory_squeezed: squeezed }));
  await chat.run(true);
  await chat.run(false);
  squeezed = false;
  await chat.run(true);
  squeezed = true;
  await chat.wait(FIRST_CHECK_MS);
  assert.equal(chat.seen.told, 2);
});

test("short replies are checked when they end, and another model is told again", async (t) => {
  let model = "m";
  const chat = setup(t, () => ({ active_model: model, gpu_memory_squeezed: true }));
  await chat.run(true);
  await chat.run(false);
  assert.deepEqual(chat.seen, { asked: 1, told: 1 });
  model = "other";
  await chat.run(true);
  await chat.run(false);
  assert.equal(chat.seen.told, 2);
});

test("a backend that does not watch is asked once, and only a long reply asks again", async (t) => {
  const chat = setup(t, () => ({ active_model: "m", gpu_memory_squeezed: null }));
  for (let i = 0; i < 4; i += 1) {
    await chat.run(true);
    await chat.run(false);
  }
  assert.equal(chat.seen.asked, 1);
  await chat.run(true);
  await chat.wait(FIRST_CHECK_MS + 4 * NEXT_CHECK_MS);
  assert.deepEqual(chat.seen, { asked: 2, told: 0 });
});

test("no check is left after a reply or after the page is gone", async (t) => {
  const chat = setup(t, () => ({ active_model: "m", gpu_memory_squeezed: false }));
  await chat.run(true);
  await chat.run(false);
  assert.equal(chat.seen.asked, 1);
  await chat.wait(10 * FIRST_CHECK_MS);
  assert.equal(chat.seen.asked, 1);
  await chat.run(true);
  chat.stop();
  await chat.wait(10 * FIRST_CHECK_MS);
  assert.equal(chat.seen.asked, 1);
});

async function replies(t: test.TestContext, order: SqueezeCause[]) {
  let cause: SqueezeCause = "other";
  const chat = setup(t, () => ({
    active_model: "m",
    gpu_memory_squeezed: true,
    gpu_memory_squeeze_cause: cause,
  }));
  for (cause of order) {
    await chat.run(true);
    await chat.run(false);
  }
  return chat.causes;
}

test("when the other program is gone, the reload is told once", async (t) => {
  assert.deepEqual(await replies(t, ["other", "other", "left_over", "left_over"]), [
    "other",
    "left_over",
  ]);
});

test("the notice about the voice model is the only one", async (t) => {
  assert.deepEqual(await replies(t, ["own", "other", "left_over"]), ["own"]);
});

test("the text says what to do", () => {
  assert.match(en.gpuMemoryNotice.ownDescription, /then load the chat model again/);
  assert.match(en.gpuMemoryNotice.reloadDescription, /Load the model again/);
  assert.match(en.gpuMemoryNotice.description, /Close it to get the full speed back/);
});

test("the reload is offered only when the chat's model is the slow one", () => {
  const local = {
    checkpoint: "unsloth/m-GGUF",
    isExternalModel: false,
    residentCheckpoint: "unsloth/m-GGUF",
    loadedModels: [{ id: "unsloth/m-GGUF" }],
  };
  assert.equal(reloadsTheSlowModel(local), true);
  for (const other of [
    { checkpoint: "external::openai::gpt", isExternalModel: true },
    { checkpoint: "" },
    { residentCheckpoint: null },
    { modelLoading: true },
    { loadedModels: [{ id: "a" }, { id: "b" }] },
  ]) {
    assert.equal(reloadsTheSlowModel({ ...local, ...other }), false);
  }
});

test("slow pictures are told once per start of the server, with the missing memory", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let running = false;
  let picture: SqueezeStatus["picture_memory"] = { missing_mib: 0 };
  let listener: Listener = () => {};
  const told: string[] = [];
  watchGpuMemory(
    {
      getState: () => ({ runningByThreadId: { a: running } }),
      subscribe: (next) => {
        listener = next;
        return () => {};
      },
    },
    async () => ({ active_model: "m", gpu_memory_squeezed: null, picture_memory: picture }),
    () => told.push("squeezed"),
    (cause, mib) => told.push(`${cause} ${mib}`),
  );
  const reply = async () => {
    for (running of [true, false]) {
      listener({ runningByThreadId: { a: running } });
      for (let i = 0; i < 5; i += 1) await Promise.resolve();
    }
  };
  await reply();
  assert.deepEqual(told, []);
  picture = { missing_mib: 13, cause: "other", server: 7 };
  await reply();
  await reply();
  assert.deepEqual(told, ["other 13"]);
  picture = { missing_mib: 0 };
  await reply();
  picture = { missing_mib: 20, cause: "other", server: 7 };
  await reply();
  assert.deepEqual(told, ["other 13"]);
  picture = { missing_mib: 13, server: 8 };
  await reply();
  assert.deepEqual(told, ["other 13", "no_room 13"]);
});

for (const [name, loaded] of [
  ["another model", [{ params: { checkpoint: "pictures" } }]],
  ["the same model again", [{ modelLoading: true }, { modelLoading: false }]],
] as const) {
  test(`${name} is asked for slow pictures after a model that is not watched`, async () => {
    let state = { runningByThreadId: {}, modelLoading: false, params: { checkpoint: "text" } };
    let listener: Listener = () => {};
    let picture: SqueezeStatus["picture_memory"] = null;
    const told: string[] = [];
    const stop = watchGpuMemory(
      {
        getState: () => state,
        subscribe: (next) => {
          listener = next;
          return () => {};
        },
      },
      async () => ({ gpu_memory_squeezed: null, picture_memory: picture }),
      () => told.push("squeezed"),
      (cause, mib) => told.push(`${cause} ${mib}`),
    );
    const set = (next: object) => {
      state = { ...state, ...next };
      listener(state);
    };
    const reply = async () => {
      for (const running of [true, false]) {
        set({ runningByThreadId: { a: running } });
        for (let i = 0; i < 5; i += 1) await Promise.resolve();
      }
    };
    await reply();
    for (const step of loaded) set(step);
    picture = { missing_mib: 13, cause: "other", server: 7 };
    await reply();
    stop();
    assert.deepEqual(told, ["other 13"]);
  });
}

test("each picture text names the missing memory", () => {
  for (const text of [
    en.gpuMemoryNotice.pictureDescription,
    en.gpuMemoryNotice.pictureOwnDescription,
    en.gpuMemoryNotice.pictureNoRoomDescription,
  ]) {
    assert.match(text, /\{mib\} MiB/);
  }
  assert.doesNotMatch(en.gpuMemoryNotice.pictureNoRoomDescription, /program/);
});
