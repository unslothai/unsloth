// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_HELD_CHARS,
  createStreamPublishGate,
} from "../src/features/chat/utils/stream-pacing.ts";
import {
  countReasoningGroups,
  createReasoningDurationTracker,
  lastReasoningGroupTextLength,
} from "../src/features/chat/utils/reasoning-duration.ts";
import { parseAssistantContent } from "../src/features/chat/utils/parse-assistant-content.ts";

import { readSrc } from "./helpers/kit.ts";

type Scheduled = {
  frames: Array<() => void>;
  timers: { run: () => void; ms: number }[];
  cancelledFrames: number[];
  clearedTimers: number[];
};

function withStubbedScheduling(body: (scheduled: Scheduled) => void): void {
  const globals = globalThis as unknown as {
    requestAnimationFrame: (cb: () => void) => number;
    cancelAnimationFrame: (handle: number) => void;
    setTimeout: (cb: () => void, ms: number) => number;
    clearTimeout: (handle: number | undefined) => void;
  };
  const real = {
    requestAnimationFrame: globals.requestAnimationFrame,
    cancelAnimationFrame: globals.cancelAnimationFrame,
    setTimeout: globals.setTimeout,
    clearTimeout: globals.clearTimeout,
  };
  const scheduled: Scheduled = {
    frames: [],
    timers: [],
    cancelledFrames: [],
    clearedTimers: [],
  };
  globals.requestAnimationFrame = (cb) => scheduled.frames.push(cb);
  globals.cancelAnimationFrame = (handle) => {
    scheduled.cancelledFrames.push(handle);
  };
  globals.setTimeout = (run, ms) => scheduled.timers.push({ run, ms });
  globals.clearTimeout = (handle) => {
    scheduled.clearedTimers.push(handle as number);
  };
  try {
    body(scheduled);
  } finally {
    Object.assign(globals, real);
  }
}

function streamThrough(canPublish: (length: number) => boolean) {
  let cumulative = "";
  const published: string[] = [];
  return {
    feed(chunk: string) {
      cumulative += chunk;
      if (canPublish(cumulative.length)) {
        published.push(cumulative);
      }
    },
    published,
    get cumulative() {
      return cumulative;
    },
    get held() {
      return cumulative.length - (published.at(-1)?.length ?? 0);
    },
  };
}

test("the gate reopens once per frame", () => {
  withStubbedScheduling(({ frames }) => {
    const canPublish = createStreamPublishGate();

    assert.equal(canPublish(1), true, "the first chunk always publishes");
    assert.equal(canPublish(2), false);
    assert.equal(canPublish(3), false);
    assert.equal(frames.length, 1, "one pending frame, not one per chunk");

    frames.shift()?.();
    assert.equal(canPublish(4), true);
    assert.equal(canPublish(5), false);
  });
});

test("a burst between frames collapses into one update", () => {
  withStubbedScheduling(({ frames }) => {
    const stream = streamThrough(createStreamPublishGate());

    ["a", "b", "c", "d", "e", "f"].forEach((chunk, index) => {
      if (index === 3) {
        frames.shift()?.();
      }
      stream.feed(chunk);
    });

    assert.deepEqual(stream.published, ["a", "abcd"]);
    assert.equal(stream.cumulative, "abcdef");
  });
});

test("a quiet tail waits for another chunk or the caller's final update", () => {
  withStubbedScheduling(({ frames }) => {
    const stream = streamThrough(createStreamPublishGate());

    stream.feed("a");
    stream.feed("b");
    stream.feed("c");
    frames.shift()?.();
    assert.deepEqual(
      stream.published,
      ["a"],
      "reopening alone cannot publish the quiet tail",
    );

    stream.feed("d");
    assert.deepEqual(stream.published, ["a", "abcd"]);
  });
});

test("a stream slower than the frame rate is never held back", () => {
  withStubbedScheduling(({ frames }) => {
    const canPublish = createStreamPublishGate();

    for (let length = 1; length <= 5; length += 1) {
      assert.equal(canPublish(length), true, `chunk ${length} publishes`);
      frames.shift()?.();
    }
  });
});

test("the gate reopens even when no frame ever comes", () => {
  withStubbedScheduling(({ frames, timers }) => {
    const canPublish = createStreamPublishGate();

    assert.equal(canPublish(1), true);
    assert.equal(canPublish(2), false);
    assert.equal(frames.length, 1, "the wait is on a frame, not a timer alone");
    assert.equal(
      timers[0]?.ms,
      500,
      "the fallback bounds one unpainted interval",
    );

    timers[0]?.run();
    assert.equal(
      canPublish(3),
      true,
      "a stream off screen still lands updates",
    );
  });
});

test("whichever wakes the gate cancels the other", () => {
  withStubbedScheduling(({ frames, cancelledFrames, clearedTimers }) => {
    const canPublish = createStreamPublishGate();
    canPublish(1);

    frames[0]?.();
    assert.deepEqual(cancelledFrames, [1], "the frame handle is released");
    assert.equal(
      clearedTimers.length,
      1,
      "the 500ms fallback is not left pending",
    );
  });
});

test("a frame arriving after the timer already reopened grants nothing extra", () => {
  withStubbedScheduling(({ frames, timers }) => {
    const canPublish = createStreamPublishGate();
    canPublish(1);

    timers[0]?.run();
    assert.equal(canPublish(2), true);
    frames[0]?.();
    assert.equal(canPublish(3), false);
  });
});

test("a closed gate publishes rather than hold more than the cap", () => {
  withStubbedScheduling(() => {
    const stream = streamThrough(createStreamPublishGate());

    stream.feed("a");
    assert.deepEqual(stream.published, ["a"]);

    stream.feed("b".repeat(MAX_HELD_CHARS - 2));
    assert.equal(
      stream.published.length,
      1,
      "a hold under the cap still coalesces",
    );

    stream.feed("cc");
    assert.equal(stream.published.length, 2, "reaching the cap publishes");
    assert.equal(stream.published.at(-1), stream.cumulative);
  });
});

test("an unpainted burst never holds more than the cap", () => {
  withStubbedScheduling(() => {
    const stream = streamThrough(createStreamPublishGate());

    for (let chunk = 0; chunk < 400; chunk += 1) {
      stream.feed("0123456789");
      assert.ok(
        stream.held < MAX_HELD_CHARS,
        `a stop after chunk ${chunk} would discard ${stream.held} characters`,
      );
    }
  });
});

test("a painting window publishes on frames, never on the cap", () => {
  withStubbedScheduling(({ frames }) => {
    const stream = streamThrough(createStreamPublishGate());

    for (let frame = 0; frame < 20; frame += 1) {
      stream.feed("x".repeat(30));
      stream.feed("x".repeat(30));
      frames.shift()?.();
    }

    assert.equal(stream.published.length, 20, "one publish per frame");
  });
});

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");

function withoutComments(source: string): string {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .split("\n")
    .map((line) => {
      const at = line.indexOf("//");
      if (at === -1) {
        return line;
      }
      const quotes = line.slice(0, at).match(/["'`]/g)?.length ?? 0;
      return quotes % 2 === 1 ? line : line.slice(0, at);
    })
    .join("\n");
}

function regionOf(from: string, to: string, maxChars = 75_000): string {
  const start = ADAPTER.indexOf(from);
  assert.notEqual(start, -1, `"${from}" is gone; this test needs rewriting`);
  const end = ADAPTER.indexOf(to, start);
  assert.notEqual(end, -1, `"${to}" is gone; this test needs rewriting`);
  // Bounds anchor drift: an edited end anchor would otherwise slide the region to a later match.
  assert.ok(
    end - start < maxChars,
    `the region from "${from}" to "${to}" is ${end - start} chars; ` +
      "an anchor has drifted and this test needs rewriting",
  );
  return withoutComments(ADAPTER.slice(start, end));
}

test("the gate paces the publish, not the bookkeeping before it", () => {
  const loop = regionOf(
    "for await (const chunk of stream) {",
    "} catch (streamError) {",
  );

  // Only the yield to assistant-ui is coalesced; stream interpretation runs on every arrival.
  const append = loop.indexOf("appendCumulative(delta)");
  const rebuild = loop.indexOf(
    "const assistantContent = liveAssistantContent()",
  );
  const track = loop.indexOf("countReasoningGroups(assistantContent)");
  const finish = loop.indexOf("reasoningDurationTracker.finishGroup()");
  const gate = loop.search(/if \([^)]*!canPublish\(streamedChars\)\) \{/);
  const publish = loop.indexOf("content: assistantContent,");

  for (const [name, at] of [
    ["the text append", append],
    ["the content rebuild", rebuild],
    ["the reasoning tracker", track],
    ["the group finish", finish],
    ["the gate", gate],
    ["the publish", publish],
  ] as const) {
    assert.notEqual(at, -1, `${name} is gone from the loop`);
  }

  assert.ok(append < rebuild, "the chunk must be accumulated before the rebuild");
  assert.ok(rebuild < track, "the tracker reads the rebuilt content");
  assert.ok(
    finish < gate,
    "the reasoning tracker must observe every arrival, not only publishing ones",
  );
  assert.ok(gate < publish, "the publish must be paced");

  const skip = loop.indexOf("continue;", gate);
  assert.ok(
    skip > gate && skip < publish,
    "a closed gate must skip the publish instead of becoming a no-op",
  );
});

test("pacing cannot change a reasoning duration", () => {
  const hasUnclosed = (text: string) =>
    text.lastIndexOf("<think>") > text.lastIndexOf("</think>");

  const run = (
    arrivals: Array<[number, string]>,
    publishes: ReadonlySet<number>,
  ) => {
    let clock = 0;
    const tracker = createReasoningDurationTracker(() => clock);
    let cumulative = "";
    let lastPublished = "";

    arrivals.forEach(([at, delta], index) => {
      clock = at;
      cumulative += delta;
      const content = parseAssistantContent(cumulative);
      const groups = countReasoningGroups(content);
      if (groups > tracker.groupCount) {
        tracker.startGroup(groups - 1);
      }
      if (groups > 0) {
        tracker.resumeGroup(groups - 1, lastReasoningGroupTextLength(content));
      }
      if (tracker.hasActiveGroup && !hasUnclosed(cumulative)) {
        tracker.finishGroup();
      }
      if (publishes.has(index)) {
        lastPublished = cumulative;
      }
    });
    return { meta: tracker.metadata(), lastPublished };
  };

  const cases: Array<[string, Array<[number, string]>]> = [
    [
      "an opening tag split across two arrivals",
      [[0, "Hello "], [1000, "<thi"], [1000, "nk>why"], [9000, "</think>"], [9500, "answer"]],
    ],
    [
      "the opening tag as its own delta",
      [[0, "<think>"], [1000, "body"], [30000, "</think>"], [30100, "answer"]],
    ],
    [
      "several complete blocks in a row",
      [[1000, "<think>a</think>"], [5000, "<think>b</think>"], [9000, "<think>c</think>"], [12000, "answer"]],
    ],
    [
      "a later pass that opens bodyless",
      [[1000, "<think>first</think>"], [2000, "text "], [3000, "<think>"], [4000, "second "], [30000, "more</think>"], [31000, "end"]],
    ],
    [
      "a long pause between the reasoning and the answer",
      [[1000, "<think>x"], [2000, "y</think>"], [32000, "answer"]],
    ],
  ];

  for (const [name, arrivals] of cases) {
    const everyChunk = run(
      arrivals,
      new Set(arrivals.map((_, index) => index)),
    );
    const onlyTheLast = run(arrivals, new Set([arrivals.length - 1]));
    assert.deepEqual(
      onlyTheLast.meta,
      everyChunk.meta,
      `pacing changed the durations for ${name}`,
    );
    assert.equal(
      onlyTheLast.lastPublished,
      everyChunk.lastPublished,
      `pacing changed the final text for ${name}`,
    );
  }
});

test("no gate timestamp is threaded through the reasoning tracker", () => {
  const source = withoutComments(ADAPTER);

  for (const leaked of [
    "gateHeldSince",
    "gateReasoningEndedAt",
    "reconcileReasoning",
    "adoptGatedReasoningGroups",
  ]) {
    assert.ok(
      !source.includes(leaked),
      `${leaked} is back: the gate is deferring interpretation again`,
    );
  }

  assert.ok(
    source.includes("reasoningDurationTracker.finishGroup()"),
    "finishGroup is being given a timestamp again",
  );
});

test("the run creates one gate, not one per chunk", () => {
  const source = withoutComments(ADAPTER);

  const construction = source.indexOf(
    "const canPublish = createStreamPublishGate()",
  );
  assert.notEqual(construction, -1, "the gate is gone");
  const loop = source.indexOf("for await (const chunk of stream) {");
  assert.notEqual(loop, -1, "the stream loop is gone");
  assert.ok(
    construction < loop,
    "a gate built inside the loop is new for every chunk, so it coalesces nothing",
  );
});

test("the live tool-argument preview shares the gate", () => {
  const preview = regionOf(
    'if (toolEvent.type === "tool_args") {',
    "\n                closeReasoningContent();",
    6_000,
  );

  const gate = preview.indexOf("if (canPublish(streamedChars)) {");
  assert.notEqual(gate, -1, "the per-argument-delta preview is not gated");
  const rebuild = preview.indexOf("content: liveAssistantContent()");
  assert.ok(rebuild > gate, "the gate must precede the message rebuild");

  // Argument deltas never reach cumulativeText, so without this the cap never fires on them.
  const count = preview.indexOf("streamedChars += fragment.length;");
  assert.ok(
    count !== -1 && count < gate,
    "arguments must count toward the cap",
  );
});

test("the gate is fed a counter that only grows", () => {
  const source = withoutComments(ADAPTER);

  assert.equal(
    source.indexOf("canPublish(cumulativeText"),
    -1,
    "the cap must not be measured against the mutable reply length",
  );
  assert.ok(source.includes("let streamedChars = 0;"), "the counter is gone");
  const writes = source.match(/streamedChars\s*[+^*/-]?=[^=]/g) ?? [];
  assert.equal(
    writes.filter((write) => write.startsWith("streamedChars +=")).length,
    writes.length - 1,
    "the counter may only be initialised once and incremented after",
  );
});

test("streaming tool-call argument deltas are paced like the text path", () => {
  const loop = regionOf(
    "for await (const chunk of stream) {",
    "} catch (streamError) {",
  );

  const count = loop.indexOf(
    "streamedChars +=\n                    argsFragment.length",
  );
  assert.notEqual(count, -1, "tool-call argument deltas are not counted");

  const gate = loop.search(/addedToolCall \|\|[\s\S]{0,80}?canPublish\(streamedChars\)/);
  assert.notEqual(gate, -1, "the tool-call delta publish is not gated");
  assert.ok(gate > count, "the fragment must be counted before the gate");

  assert.ok(
    loop.includes("addedToolCall = true;"),
    "a newly created tool call no longer forces a publish",
  );
});

test("the gate is fed every arrival, not only the tool-call ones", () => {
  const loop = regionOf(
    "for await (const chunk of stream) {",
    "} catch (streamError) {",
  );

  assert.ok(
    loop.includes("streamedChars += reasoning.length + delta.length;"),
    "text and reasoning arrivals are not counted toward the cap",
  );
});

test("a cap-forced publish resets the baseline for the next one", () => {
  withStubbedScheduling(() => {
    const canPublish = createStreamPublishGate();
    assert.equal(canPublish(0), true, "the first chunk publishes");

    for (let cycle = 1; cycle <= 4; cycle += 1) {
      const at = cycle * MAX_HELD_CHARS;
      assert.equal(canPublish(at - 1), false, `cycle ${cycle} held below cap`);
      assert.equal(canPublish(at), true, `cycle ${cycle} published at the cap`);
    }
  });
});

test("the backend tool events publish ungated", () => {
  const loop = regionOf(
    "for await (const chunk of stream) {",
    "} catch (streamError) {",
  );

  const preview = loop.indexOf('if (toolEvent.type === "tool_args") {');
  const events = loop.indexOf("const toolProvenance = parseToolProvenance(");
  assert.ok(preview !== -1 && events > preview, "the tool-event branch moved");

  const between = loop.slice(preview, events);
  const previewGate = between.indexOf("if (canPublish(streamedChars)) {");
  assert.notEqual(previewGate, -1, "the argument preview is not paced");

  const gates = between.match(/canPublish\(/g) ?? [];
  assert.equal(
    gates.length,
    1,
    "a state-bearing tool event is being paced along with the preview",
  );

  const publish = loop.indexOf("yield {", events);
  const after = loop.slice(events, publish);
  assert.ok(
    !after.includes("canPublish("),
    "the tool-event publish itself is paced",
  );
});

test("a state-bearing provider delta is never held by the gate", () => {
  const loop = regionOf(
    "for await (const chunk of stream) {",
    "} catch (streamError) {",
  );

  // Replay state reaches the message only through a yield, so gating it loses it on Stop.
  assert.ok(
    loop.includes("let replayStateChanged = false;"),
    "replay state changes are not tracked",
  );
  const gate = loop.search(/if \(!replayStateChanged && !canPublish\(/);
  assert.notEqual(gate, -1, "replay state does not force a publish");
});

test("a content-free replay delta still reaches the message", () => {
  const loop = regionOf(
    "for await (const chunk of stream) {",
    "} catch (streamError) {",
  );

  // Signature-only and text-free terminal deltas hit the empty-content skip before the gate.
  const replaySkip = loop.indexOf(
    "if (replayStateChanged && !delta && !reasoning) {",
  );
  const emptySkip = loop.indexOf("if (!delta && !reasoning) {");
  assert.notEqual(replaySkip, -1, "content-free replay metadata is dropped");
  assert.ok(
    replaySkip < emptySkip,
    "replay state must be handled before the empty-content skip",
  );
});

test("a per-call thought signature forces a publish", () => {
  const source = withoutComments(ADAPTER);

  // Gemini rejects the next turn without the per-call signature, and updating an existing call
  // sets no addedToolCall.
  const update = source.indexOf("const prevExtra =");
  assert.notEqual(update, -1, "the existing-call update path is gone");
  const window = source.slice(update, update + 1400);
  assert.ok(
    window.includes("replayStateChanged = true"),
    "a changed per-call extra_content does not force a publish",
  );
  assert.ok(
    window.includes("incomingExtra !== undefined"),
    "the latch fires on calls that carry no extra_content at all",
  );

  const decide = source.indexOf("addedToolCall ||", update);
  assert.ok(
    decide !== -1 &&
      source.slice(decide, decide + 120).includes("replayStateChanged"),
    "the tool-call publish ignores the replay latch",
  );
});

test("a chunk with nothing new to show does not spend a gate cycle", () => {
  const loop = regionOf(
    "for await (const chunk of stream) {",
    "} catch (streamError) {",
  );

  const emptied = loop.indexOf("assistantContent.length === 0");
  const unchanged = loop.indexOf(
    "cumulativeText.length === textLenBeforeChunk",
  );
  const gate = loop.search(/if \([^)]*!canPublish\(streamedChars\)\) \{/);
  assert.notEqual(emptied, -1, "an emptied reply still reaches the gate");
  assert.notEqual(unchanged, -1, "an unchanged reply still reaches the gate");
  assert.ok(
    emptied < gate && unchanged < gate,
    "the skip must come before the gate is asked",
  );

  const start = loop.lastIndexOf("if (", Math.min(emptied, unchanged));
  const skip = loop.slice(start, gate);
  assert.ok(
    skip.includes("!replayStateChanged"),
    "the skip can drop a state-bearing publish",
  );
});

test("a scheduler that calls back synchronously does not throw", () => {
  const globals = globalThis as unknown as {
    requestAnimationFrame: (cb: () => void) => number;
  };
  const real = globals.requestAnimationFrame;
  // Polyfills or test doubles may call back synchronously; throwing would fail the generation.
  globals.requestAnimationFrame = (cb) => {
    cb();
    return 1;
  };
  try {
    const canPublish = createStreamPublishGate();
    assert.equal(canPublish(0), true);
    assert.equal(canPublish(1), true, "the synchronous frame reopened the gate");
  } finally {
    globals.requestAnimationFrame = real;
  }
});

test("a cap-forced publish does not arm a second frame or timer", () => {
  withStubbedScheduling((scheduled) => {
    const canPublish = createStreamPublishGate();
    canPublish(0);
    assert.equal(scheduled.frames.length, 1);
    assert.equal(scheduled.timers.length, 1);

    canPublish(MAX_HELD_CHARS);
    canPublish(MAX_HELD_CHARS * 2);
    assert.equal(scheduled.frames.length, 1, "the cap re-armed a frame");
    assert.equal(scheduled.timers.length, 1, "the cap re-armed a timer");
  });
});

test("hold after a publish asks for a trailing publish at the next reopen (#20376)", async () => {
  let reopened: Promise<void> | null = null;
  withStubbedScheduling(({ frames }) => {
    const canPublish = createStreamPublishGate();
    assert.equal(canPublish(1), true);
    assert.equal(canPublish.heldUntilReopen(), null, "nothing held after a publish");
    canPublish.hold();
    reopened = canPublish.heldUntilReopen();
    assert.ok(reopened, "a held publish must wait for the reopen");
    frames.shift()?.();
  });
  await reopened;
});
