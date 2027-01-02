// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";

import { readSrc } from "./helpers/kit.ts";

const HOOK = readSrc("components/assistant-ui/use-intent-aware-autoscroll.tsx");
const EXPORT_KEYWORD = /^export /;

const between = (from: string, to: string): string => {
  const start = HOOK.indexOf(from);
  assert.notEqual(start, -1, `source assertion anchor is gone: ${from}`);
  const end = HOOK.indexOf(to, start + from.length);
  assert.notEqual(end, -1, `source assertion anchor is gone: ${to}`);
  return HOOK.slice(start, end);
};

test("an upward scroll that arrives with a shorter page is content leaving, not the reader leaving the bottom", () => {
  const body = between("const onScroll = () => {", "\n      };");
  assert.match(body, /const scrollHeight = el\.scrollHeight;/);
  assert.match(
    body,
    /if \(\s*distanceDelta > 0 &&\s*!clamped &&\s*\(keyed \|\| scrollHeight >= lastScrollHeight\)\s*\) \{\s*upwardAccumulator \+= distanceDelta;/,
    "a removal clamps scrollTop and content regrown before the scroll event lands must not read as the reader scrolling up, unless a scroll-up key was just pressed",
  );
  assert.match(body, /lastScrollHeight = scrollHeight;\s*lastStabilizerPx = stabilizerPx;\s*requestTick\(\);/, "the height baseline advances with every scroll event");
});

test("leaving a pinned bottom as the page changes height, with no key or pointer behind it, is a clamp", () => {
  const body = between("const onScroll = () => {", "\n      };");
  assert.match(
    body,
    /const clamped =\s*lastDistanceFromBottom <= AT_BOTTOM_THRESHOLD_PX &&\s*\(scrollHeight !== lastScrollHeight \|\|\s*stabilizerPx !== lastStabilizerPx \|\|\s*rowsToggledSinceScroll \|\|[^&]*\(mutatedSinceScroll &&\s*-delta <= clientHeight \/ 4 &&\s*runSettling\(\)\)\) &&\s*!keyed &&\s*!pointerHeld;/,
    "a row below shrinking as the next one lands pulls scrollTop up in the same event; detaching there stops the stream following",
  );
  assert.match(HOOK, /el\.addEventListener\("pointerdown", onPointerDown, \{ passive: true \}\);/, "a scrollbar drag starts with a pointerdown on the viewport");
  assert.match(HOOK, /el\.ownerDocument\.addEventListener\("pointerup", onPointerUp, true\);/);
  assert.match(HOOK, /el\.removeEventListener\("pointerdown", onPointerDown\);/);
  assert.match(HOOK, /el\.ownerDocument\.removeEventListener\("pointerup", onPointerUp, true\);/);
});

test("a distant row skipped or released at a pinned bottom is a clamp, even when scrollHeight reads unchanged", () => {
  // Row swaps move only scrollTop.
  assert.match(HOOK, /import \{ ROW_DISTANT_ATTRIBUTE \} from "@\/components\/assistant-ui\/distant-rows";/);
  const observe = between("mutationObserver.observe(el, {", "});");
  assert.match(observe, /attributeFilter: \[[^\]]*ROW_DISTANT_ATTRIBUTE,?\s*\]/, "the toggle reaches the hook");
  const mutation = between("const onMutation = (records: MutationRecord[]): void => {", "\n      };");
  assert.match(
    mutation,
    /if \(records\.some\(\(record\) => record\.attributeName === ROW_DISTANT_ATTRIBUTE\)\) \{\s*rowsToggledSinceScroll = true;\s*\}/,
  );
  const body = between("const onScroll = () => {", "\n      };");
  assert.match(body, /rowsToggledSinceScroll = false;\s*mutatedSinceScroll = false;\s*lastScrollTop = scrollTop;/, "one scroll event consumes the toggle");
});

test("the correction resyncs the height baseline with the others", () => {
  const body = between("adjustImplRef.current = (", "const onWheel = ");
  assert.match(body, /lastScrollTop = el\.scrollTop;\s*lastDistanceFromBottom = distanceFromBottom\(\);\s*lastScrollHeight = el\.scrollHeight;/);
});

test("the height baseline starts from the attached viewport", () => {
  assert.match(HOOK, /let lastDistanceFromBottom = distanceFromBottom\(\);\s*let lastScrollHeight = el\.scrollHeight;/);
});

test("a scroll-up key opens the window in which a shorter page still counts as the reader leaving", () => {
  const handler = between("const onKeyDown = (e: KeyboardEvent) => {", "const onTouchStart = ");
  for (const key of ['e.key === "ArrowUp"', 'e.key === "PageUp"', 'e.key === "Home"', '(e.key === " " && e.shiftKey)']) {
    assert.ok(handler.includes(key), `listens for ${key}`);
  }
  assert.match(handler, /e\.defaultPrevented/, "a key the page already handled does not scroll");
  assert.match(handler, /target\?\.isContentEditable \|\|\s*target\?\.closest\("input, textarea, select"\)/, "keys typed into the composer or a field move a caret, not the thread");
  assert.match(handler, /scrollKeyAt = performance\.now\(\);/);
  assert.match(HOOK, /el\.ownerDocument\.addEventListener\("keydown", onKeyDown, \{\s*passive: true,\s*\}\);/);
  assert.match(HOOK, /el\.ownerDocument\.removeEventListener\("keydown", onKeyDown\);/);
});

test("the first pin waits for the messages, then gives way to any later detach", () => {
  const tick = between("const tick = (): void => {", "const following =");
  assert.match(
    tick,
    /if \(pendingInitialPin && el\.querySelector\("\[data-role\]"\) !== null\) \{\s*pendingInitialPin = false;\s*if \(el\.scrollHeight > el\.clientHeight\) \{\s*parkedRef\.current = false;\s*userDetachedRef\.current = false;\s*extendFollow\(\);\s*\}\s*\}/,
    "a thread that opens without overflowing has nothing to pin, so opening a card by hand in it later keeps the view where the reader put it",
  );
});

/** Runs the hook itself on a viewport that clamps scrollTop whenever layout is read, as a browser does. */
function followedViewport() {
  const source = ts.createSourceFile("hook.tsx", HOOK, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const names = [
    "AT_BOTTOM_THRESHOLD_PX", "RE_ATTACH_THRESHOLD_PX", "TOUCH_MOVE_THRESHOLD_PX", "UPWARD_DETACH_THRESHOLD_PX",
    "SCROLL_KEY_WINDOW_MS", "FOLLOW_SETTLE_MS", "SETTLE_CHECK_MS", "STABILIZER_MAX_PX", "useIntentAwareAutoScroll",
  ];
  const parts = names.map((name) => {
    const node = source.statements.find(
      (statement) =>
        (ts.isFunctionDeclaration(statement) && statement.name?.text === name) ||
        (ts.isVariableStatement(statement) &&
          statement.declarationList.declarations.some((declaration) => declaration.name.getText(source) === name)),
    );
    assert.ok(node, `${name} is gone; this test needs rewriting`);
    return node.getText(source).replace(EXPORT_KEYWORD, "");
  });
  const code = ts.transpileModule(`${parts.join("\n")}\nreturn useIntentAwareAutoScroll;`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;

  let now = 0;
  let frames: (() => void)[] = [];
  const timers = new Map<number, { at: number; run: () => void }>();
  let timerId = 0;
  let mutate: (records: { attributeName: string | null }[]) => void = () => undefined;
  const noop = () => undefined;
  const globals = {
    useRef: <T>(current: T) => ({ current }),
    useCallback: <T>(fn: T) => fn,
    useMemo: <T>(fn: () => T) => fn(),
    useAui: () => ({ thread: Object.assign(() => ({ getState: () => ({ isRunning: true }) }), { source: {} }) }),
    useAuiEvent: noop,
    useChatPreferencesStore: { getState: () => ({ autoScrollWhileGenerating: true }), subscribe: () => noop },
    ROW_DISTANT_ATTRIBUTE: "data-row-distant",
    performance: { now: () => now },
    requestAnimationFrame: (run: () => void) => frames.push(run),
    cancelAnimationFrame: noop,
    clearTimeout: (id: number) => timers.delete(id),
    window: {
      setTimeout: (run: () => void, ms: number) => {
        timerId += 1;
        timers.set(timerId, { at: now + ms, run });
        return timerId;
      },
    },
    ResizeObserver: class { observe = noop; disconnect = noop; },
    MutationObserver: class {
      constructor(callback: typeof mutate) { mutate = callback; }
      observe = noop;
      disconnect = noop;
    },
  };
  const runHook = new Function(...Object.keys(globals), code)(...Object.values(globals));

  const clientHeight = 800;
  const page = { hidden: false, addEventListener: noop, removeEventListener: noop };
  let content = 4000;
  let stabilizer = 0;
  let top = 0;
  let scrolled = false;
  const listeners = new Map<string, () => void>();
  const max = () => Math.max(0, content + stabilizer - clientHeight);
  const layout = () => {
    if (top > max()) {
      top = max();
      scrolled = true;
    }
  };
  const spacer = {
    style: {
      setProperty: (_name: string, value: string) => { stabilizer = Number.parseFloat(value); },
      removeProperty: () => { stabilizer = 0; },
    },
  };
  const el = {
    get scrollHeight() { layout(); return Math.max(clientHeight, content + stabilizer); },
    get scrollTop() { layout(); return top; },
    clientHeight,
    clientWidth: 700,
    scrollTo({ top: next }: { top: number }) {
      layout();
      const clampedTop = Math.max(0, Math.min(next, max()));
      if (clampedTop !== top) {
        top = clampedTop;
        scrolled = true;
      }
    },
    toggleAttribute: noop,
    querySelector: (selector: string) => (selector.includes("aui-scroll-stabilizer") ? spacer : {}),
    addEventListener: (type: string, listener: () => void) => listeners.set(type, listener),
    removeEventListener: noop,
    ownerDocument: page,
  };
  // One rendering step in the browser's order: timers, the scroll event, animations, then rAF.
  const frame = (animate: () => void = noop) => {
    now += 16;
    for (const [id, timer] of [...timers]) {
      if (timer.at <= now) {
        timers.delete(id);
        timer.run();
      }
    }
    if (scrolled) {
      scrolled = false;
      listeners.get("scroll")?.();
    }
    animate();
    const due = frames;
    frames = [];
    for (const run of due) {
      run();
    }
  };
  const distance = () => content + stabilizer - top - clientHeight;

  runHook().ref(el);
  for (let i = 0; i < 4; i++) {
    frame();
  }
  assert.equal(distance(), 0, "the run starts pinned");
  return {
    page,
    frame,
    distance,
    mutate: (attributeName: string | null) => mutate([{ attributeName }]),
    grow: (px: number) => { content += px; },
    layout,
    jump: (px: number) => el.scrollTo({ top: top - px }),
    spacer: () => stabilizer,
  };
}

test("a block collapsing a frame at a time mid-run keeps the stream followed", () => {
  const view = followedViewport();
  // A reasoning block or tool card collapsing animates its height away with no further mutation.
  view.mutate("data-state");
  for (let i = 0; i < 6; i++) {
    view.frame(() => view.grow(-2));
  }
  // The stream goes on below it.
  view.grow(300);
  view.mutate(null);
  for (let i = 0; i < 4; i++) {
    view.frame();
  }
  assert.ok(
    view.distance() <= 2,
    `the new text stayed ${view.distance()}px below the fold: the stabilizer's refill hid the clamp, so it read as a scroll up`,
  );
});

test("a reply that settles shorter on a hidden page leaves no blank space under it", () => {
  const view = followedViewport();
  view.grow(-10);
  view.mutate(null);
  view.frame();
  assert.equal(view.spacer(), 10, "a page someone watches is held still");
  // Hidden pages run no frames, so only the mutation itself can take the spacer out.
  view.page.hidden = true;
  view.mutate(null);
  assert.equal(view.spacer(), 0);
  view.grow(-10);
  view.mutate(null);
  assert.equal(view.spacer(), 0);
  assert.equal(view.distance(), 0, "still at the end of the reply");
  view.page.hidden = false;
  for (let i = 0; i < 60; i++) {
    view.frame();
  }
  assert.equal(view.spacer(), 0);
  assert.equal(view.distance(), 0);
});

test("a card that closes and regrows before the pin's own scroll event keeps the stream followed", () => {
  const view = followedViewport();
  view.grow(40);
  view.mutate(null);
  view.frame();
  // The event for that pin already reads the next text, 28px below the view; the tick then pins it.
  view.grow(28);
  view.mutate(null);
  view.frame();
  // One card closes, which moves the view up, and the next opens before the event for the second pin.
  view.grow(-100);
  view.layout();
  view.grow(150);
  view.mutate(null);
  for (let i = 0; i < 4; i++) {
    view.frame();
  }
  assert.ok(view.distance() <= 2, `the new text stayed ${view.distance()}px below the fold`);
});

test("a card replaced by one of the same height keeps the stream followed", () => {
  const view = followedViewport();
  view.grow(-84);
  view.layout();
  view.grow(84);
  view.mutate(null);
  for (let i = 0; i < 4; i++) {
    view.frame();
  }
  assert.ok(view.distance() <= 2, `the view stayed ${view.distance()}px above the bottom`);
});

test("a scroll up that no card explains still leaves the bottom mid-run", () => {
  const still = followedViewport();
  still.jump(84);
  for (let i = 0; i < 4; i++) {
    still.frame();
  }
  assert.equal(still.distance(), 84, "nothing in the page changed, so the reader scrolled");
  const found = followedViewport();
  found.mutate(null);
  found.jump(400);
  for (let i = 0; i < 4; i++) {
    found.frame();
  }
  assert.equal(found.distance(), 400, "find in page moves further than a swapped card");
});
