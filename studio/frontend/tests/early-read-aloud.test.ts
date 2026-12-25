// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import {
  createEarlyReadFeed,
  currentEarlyReadFeed,
  runEarlyReadAudio,
  settledSpeechSentences,
  withEarlyReadFeed,
} from "../src/features/chat/voice/early-read-aloud.ts";

const turn = () => new Promise<void>((resolve) => setImmediate(resolve));

test("waits for a settled sentence, preserves abbreviations, and flushes on completion", () => {
  assert.deepEqual(settledSpeechSentences("Dr. Smith"), []);
  assert.deepEqual(settledSpeechSentences("The value is 3.5. We continue"), [
    "The value is 3.5.",
  ]);
  assert.deepEqual(settledSpeechSentences("Hello there.", true), [
    "Hello there.",
  ]);
  assert.deepEqual(settledSpeechSentences("Hello there."), []);
  assert.deepEqual(settledSpeechSentences("Hello there. Next"), [
    "Hello there.",
  ]);
});

test("queues the first sentence before the final reply and drains the tail exactly once", async () => {
  const feed = createEarlyReadFeed();
  feed.push("Hello there. The second");
  assert.equal(await feed.take(), "Hello there.");
  feed.push("Hello there. The second");
  const waiting = feed.take();
  feed.push("Hello there. The second sentence. And the last.");
  assert.equal(await waiting, "The second sentence.");
  feed.push("Hello there. The second sentence. And the last.", true);
  assert.equal(await feed.take(), "And the last.");
  assert.equal(await feed.take(), null);
});

test("an edited prefix cancels instead of re-speaking a changed answer", async () => {
  const feed = createEarlyReadFeed();
  feed.push("Original statement. Next");
  assert.equal(await feed.take(), "Original statement.");
  feed.push("Changed statement. Next");
  assert.equal(feed.signal.aborted, true);
  assert.equal(await feed.take(), null);
});

test("cancel wakes a pending reader", async () => {
  const feed = createEarlyReadFeed();
  const waiting = feed.take();
  feed.cancel();
  assert.equal(await waiting, null);
});

test("handoff is synchronous and cleared even when the runtime throws", () => {
  const feed = createEarlyReadFeed();
  assert.equal(currentEarlyReadFeed(), undefined);
  assert.throws(() =>
    withEarlyReadFeed(feed, () => {
      assert.equal(currentEarlyReadFeed(), feed);
      throw new Error("runtime unavailable");
    }),
  );
  assert.equal(currentEarlyReadFeed(), undefined);
});

test("starts audio before final text and prefetches without overlapping playback", async () => {
  const feed = createEarlyReadFeed();
  const generated: string[] = [];
  const playing: string[] = [];
  const released: string[] = [];
  const ends: string[] = [];
  const playback: { release?: () => void } = {};
  let active = 0;
  runEarlyReadAudio(feed, {
    generate: async (text) => {
      generated.push(text);
      return text;
    },
    play: async (url) => {
      active++;
      assert.equal(active, 1);
      playing.push(url);
      await new Promise<void>((resolve) => {
        playback.release = resolve;
      });
      active--;
    },
    release: (url) => released.push(url),
    markRunning: () => {},
    end: (reason) => ends.push(reason),
  });
  feed.push("First sentence. Second");
  await turn();
  assert.deepEqual(playing, ["First sentence."]);
  feed.push("First sentence. Second sentence. Last part");
  await turn();
  assert.deepEqual(generated, ["First sentence.", "Second sentence."]);
  assert.deepEqual(playing, ["First sentence."]);
  feed.push("First sentence. Second sentence. Last part.", true);
  playback.release?.();
  await turn();
  assert.deepEqual(playing, ["First sentence.", "Second sentence."]);
  playback.release?.();
  await turn();
  assert.deepEqual(playing, [
    "First sentence.",
    "Second sentence.",
    "Last part.",
  ]);
  playback.release?.();
  await turn();
  assert.deepEqual(ends, ["finished"]);
  assert.deepEqual(released, playing);
});

test("cancelling while synthesis is pending releases a late result without playing it", async () => {
  const feed = createEarlyReadFeed();
  const audio: { resolve?: (url: string) => void } = {};
  const played: string[] = [];
  const released: string[] = [];
  const ends: string[] = [];
  const session = runEarlyReadAudio(feed, {
    generate: () =>
      new Promise<string>((resolve) => {
        audio.resolve = resolve;
      }),
    play: async (url) => {
      played.push(url);
    },
    release: (url) => released.push(url),
    markRunning: () => {},
    end: (reason) => ends.push(reason),
  });
  feed.push("First sentence. Next");
  await turn();
  session.cancel();
  audio.resolve?.("late");
  await turn();
  assert.deepEqual(played, []);
  assert.deepEqual(released, ["late"]);
  assert.deepEqual(ends, ["cancelled"]);
});

test("synthesis errors stop the feed and never start future audio", async () => {
  const feed = createEarlyReadFeed();
  const ends: string[] = [];
  const played: string[] = [];
  runEarlyReadAudio(feed, {
    generate: async () => {
      throw new Error("TTS unavailable");
    },
    play: async (url) => {
      played.push(url);
    },
    release: () => {},
    markRunning: () => {},
    end: (reason) => ends.push(reason),
  });
  feed.push("First sentence. Next");
  await turn();
  assert.equal(feed.signal.aborted, true);
  assert.deepEqual(ends, ["error"]);
  assert.deepEqual(played, []);
});
