// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import * as dictation from "../src/features/chat/adapters/dictation-progress.ts";
import {
  decideAutoRead,
  type AutoReadMessage,
} from "../src/features/chat/utils/auto-read-aloud.ts";
import {
  stopActiveSpeech,
  trackedSpeechAdapter,
} from "../src/features/chat/voice/active-speech.ts";
import * as earlyRead from "../src/features/chat/voice/early-read-aloud.ts";
import * as routing from "../src/features/chat/voice/speech-routing.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

// Exercise the real read-aloud component and shared dictation/early-feed state.
// A fake assistant runtime submits cumulative text; the speaker is a tracked
// in-memory utterance, not a microphone or speech model.
function mountReader() {
  const messages: AutoReadMessage[] = [
    { id: "u1", role: "user", content: [{ type: "text", text: "Hi" }] },
  ];
  const state = { messages, isLoading: false, speech: undefined };
  const item = { id: "test-chat", remoteId: null };
  const events = new Map<string, () => void>();
  const cleanups: (() => void)[] = [];
  const feeds: earlyRead.EarlyReadFeed[] = [];
  let ordinaryReads = 0;
  const adapter = trackedSpeechAdapter({
    speak: () => {
      const feed = earlyRead.currentEarlyReadFeed();
      if (feed) {
        feed.accept();
        feeds.push(feed);
      } else ordinaryReads++;
      const status = { type: "running" };
      let notify = () => {};
      return {
        status,
        cancel: () => {
          feed?.cancel();
          status.type = "ended";
          notify();
        },
        subscribe: (callback: () => void) => {
          notify = callback;
          return () => {};
        },
      } as never;
    },
  });
  const thread = {
    getState: () => state,
    stopSpeaking: stopActiveSpeech,
    message: () => ({ speak: () => adapter.speak("answer") }),
  };
  const aui = {
    thread: () => thread,
    threadListItem: () => ({ getState: () => item }),
    threads: () => ({
      __internal_getAssistantRuntime: () => ({
        threads: { getById: () => thread },
      }),
    }),
  };
  const settings = {
    ttsEnabled: true,
    autoReadAloud: true,
    ttsEngine: "studio",
  };
  const useStore = Object.assign(
    (select: (s: typeof settings) => unknown) => select(settings),
    { getState: () => settings },
  );
  const { AutoReadAloud } = loadWithStubs<{ AutoReadAloud: () => null }>(
    new URL(
      "../src/components/assistant-ui/auto-read-aloud.tsx",
      import.meta.url,
    ),
    {
      "@/features/chat": { decideAutoRead, useChatActive: () => true },
      "@/features/settings": { useVoiceSettingsStore: useStore },
      "@/features/scheduled-tasks": {
        useUnseenScheduledRuns: (
          select: (s: { pendingReadAloudThreadId: null }) => unknown,
        ) => select({ pendingReadAloudThreadId: null }),
      },
      "@/features/characters": { useInCharacterChat: () => false },
      "@/features/chat/adapters/dictation-progress": dictation,
      "@/features/chat/voice/speech-routing": routing,
      "@/features/chat/voice/early-read-aloud": earlyRead,
      "@/features/chat/utils/speech-text": {
        markdownToSpeechText: (s: string) => s,
      },
      "@/features/chat/search-images/search-images": {
        stripSearchImageTokens: (s: string) => s,
      },
      "@assistant-ui/react": {
        useAui: () => aui,
        useAuiState: (
          select: (s: {
            thread: typeof state;
            threadListItem: typeof item;
          }) => unknown,
        ) => select({ thread: state, threadListItem: item }),
        useAuiEvent: (name: string, handler: () => void) =>
          events.set(name, handler),
      },
      react: {
        useRef: (current: unknown) => ({ current }),
        useCallback: (fn: unknown) => fn,
        useEffect: (fn: () => (() => void) | undefined) => {
          const cleanup = fn();
          if (cleanup) cleanups.push(cleanup);
        },
      },
    },
  );
  AutoReadAloud();
  const fire = (name: string) => {
    const event = events.get(name);
    assert.ok(event, `missing ${name} handler`);
    event();
  };
  return {
    feeds,
    ordinaryReads: () => ordinaryReads,
    start: () => fire("thread.runStart"),
    finish: () => fire("thread.runEnd"),
    answer(text: string, status = "running") {
      const msg = {
        id: "a1",
        role: "assistant",
        status: { type: status },
        content: [{ type: "text", text }],
      };
      if (messages.length === 1) messages.push(msg);
      else messages[1] = msg;
    },
    dispose: () => {
      for (const cleanup of cleanups) cleanup();
      stopActiveSpeech();
    },
  };
}

test("automatic Studio speech cannot begin or fall back while dictation records", (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const reader = mountReader();
  const mic = dictation.createDictationProgress();
  try {
    reader.start();
    reader.answer("First sentence. Second");
    t.mock.timers.tick(150);
    reader.answer("First sentence. Second sentence.", "complete");
    reader.finish();
    assert.equal(reader.feeds.length, 0);
    assert.equal(reader.ordinaryReads(), 0);
  } finally {
    mic.setPhase("ended");
    reader.dispose();
  }
});

test("recording during generation cancels the existing early reader and prevents restart", async (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const reader = mountReader();
  try {
    reader.start();
    reader.answer("First sentence. Second");
    t.mock.timers.tick(150);
    assert.equal(reader.feeds.length, 1);
    assert.equal(await reader.feeds[0].take(), "First sentence.");
    const mic = dictation.createDictationProgress();
    try {
      t.mock.timers.tick(150);
      assert.equal(reader.feeds[0].signal.aborted, true);
      reader.answer("First sentence. Second sentence.", "complete");
      reader.finish();
      assert.equal(await reader.feeds[0].take(), null);
      assert.equal(reader.feeds.length, 1);
      assert.equal(reader.ordinaryReads(), 0);
    } finally {
      mic.setPhase("ended");
    }
  } finally {
    reader.dispose();
  }
});

test("normal early playback and final tail remain available without recording", async (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const reader = mountReader();
  try {
    reader.start();
    reader.answer("First sentence. Second");
    t.mock.timers.tick(150);
    assert.equal(reader.feeds.length, 1);
    const feed = reader.feeds[0];
    assert.equal(await feed.take(), "First sentence.");
    reader.answer("First sentence. Second sentence.", "complete");
    reader.finish();
    assert.equal(await feed.take(), "Second sentence.");
    assert.equal(await feed.take(), null);
    assert.equal(reader.ordinaryReads(), 0);
    // Dictation startup uses the existing shared stopActiveSpeech hook; it also
    // cancels the early utterance after runEnd while synthesized audio plays.
    stopActiveSpeech();
    assert.equal(feed.signal.aborted, true);
  } finally {
    reader.dispose();
  }
});

test("recording starts after text completion and immediately interrupts the early reader", async (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const reader = mountReader();
  try {
    reader.start();
    reader.answer("First sentence. Second");
    t.mock.timers.tick(150);
    const feed = reader.feeds[0];
    assert.equal(await feed.take(), "First sentence.");
    reader.answer("First sentence. Second sentence.", "complete");
    reader.finish();
    assert.equal(await feed.take(), "Second sentence.");
    // The text is done and polling has stopped, but a clip can still be playing.
    // Drive the real recording state, without manually invoking stopActiveSpeech.
    const mic = dictation.createDictationProgress();
    try {
      assert.equal(feed.signal.aborted, true);
      assert.equal(await feed.take(), null);
      assert.equal(reader.ordinaryReads(), 0);
    } finally {
      mic.setPhase("ended");
    }
  } finally {
    reader.dispose();
  }
});

test("resuming a paused microphone immediately interrupts the completed reply", async (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const reader = mountReader();
  const mic = dictation.createDictationProgress();
  mic.setPhase("paused");
  try {
    reader.start();
    reader.answer("First sentence. Second");
    t.mock.timers.tick(150);
    const feed = reader.feeds[0];
    assert.equal(await feed.take(), "First sentence.");
    reader.answer("First sentence. Second sentence.", "complete");
    reader.finish();
    assert.equal(feed.signal.aborted, false);
    mic.resume();
    assert.equal(feed.signal.aborted, true);
    assert.equal(await feed.take(), null);
    assert.equal(reader.ordinaryReads(), 0);
  } finally {
    mic.setPhase("ended");
    reader.dispose();
  }
});
