// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Without a GPU, Chromium still has a compositor thread. Letting it step the decorations saves the page's own frame
// (timer, restyle, commit) for every step. All steps start on one shared 15 fps grid, so they change in the same
// frame: out of phase, each would redraw the window again.

import { softwareCompositing } from "../chat-background/software-compositing.ts";
import { isBlink } from "./canvas-2d.ts";
import { holidayHeld, onHolidayHold } from "./hold.ts";

export const STEP_MS = 1000 / 15;
const HALF_VSYNC_MS = 1000 / 120;

/** Software-composited Chromium: decorations step on its compositor thread. */
export function compositorSteps(): boolean {
  return (
    typeof navigator !== "undefined" &&
    typeof document !== "undefined" &&
    isBlink(navigator.userAgent) &&
    typeof document.timeline?.currentTime === "number" &&
    softwareCompositing()
  );
}

let origin: number | undefined;

// Halfway between two frames: on a vsync, rounding could show one step's changes in two different frames.
function gridOrigin(): number {
  origin ??= Number(document.timeline.currentTime) + HALF_VSYNC_MS;
  return origin;
}

/** The last step edge at or before `now` (both on the document timeline, in ms). */
export function stepEdge(now: number): number {
  const from = gridOrigin();
  // The epsilon keeps an edge computed by this function on its own step.
  return from + Math.floor((now - from) / STEP_MS + 1e-6) * STEP_MS;
}

const PREFIXES = ["holiday-", "deco-", "fireside-"];

export function decorationName(name: string): boolean {
  return PREFIXES.some((p) => name.startsWith(p));
}

export function endlessDecoration(a: Animation): boolean {
  const name = (a as Partial<CSSAnimation>).animationName;
  return (
    typeof name === "string" &&
    decorationName(name) &&
    a.effect?.getComputedTiming().iterations === Number.POSITIVE_INFINITY
  );
}

/** How many rounds of a `duration` ms animation fill a whole number of steps (within 1%), so its loop stays on the grid. */
export function wholeRounds(duration: number): number {
  for (let n = 1; n <= 10; n++) {
    const steps = (duration * n) / STEP_MS;
    if (Math.abs(steps - Math.round(steps)) < 0.01) {
      return n;
    }
  }
  return 1;
}

/** The same animation with its progress held between grid edges: `rounds` of it in one iteration of whole steps. */
export function steppedCopy(
  frames: ComputedKeyframe[],
  timing: EffectTiming,
): { keyframes: Keyframe[]; timing: KeyframeAnimationOptions } {
  const duration = Number(timing.duration);
  const alternate = String(timing.direction ?? "normal").startsWith("alternate");
  const rounds = alternate ? 1 : wholeRounds(duration);
  const keyframes: Keyframe[] = [];
  for (let i = 0; i < rounds; i++) {
    for (const { computedOffset, ...frame } of frames) {
      keyframes.push({ ...frame, offset: (i + computedOffset) / rounds });
    }
  }
  return {
    keyframes,
    timing: {
      duration: duration * rounds,
      direction: timing.direction,
      iterations: Number.POSITIVE_INFINITY,
      easing: `steps(${Math.max(1, Math.round((duration * rounds) / STEP_MS))})`,
    },
  };
}

// Each decoration's own CSS animation stays, paused, under its copy: it is what a palette or motion change cancels.
const copies = new Map<Animation, Animation>();

function drop(source: Animation): void {
  copies.get(source)?.cancel();
  copies.delete(source);
}

function copy(source: Animation): void {
  const effect = source.effect as KeyframeEffect;
  const target = effect.target;
  if (!target) {
    return;
  }
  const { keyframes, timing } = steppedCopy(
    effect.getKeyframes(),
    effect.getTiming(),
  );
  const now = Number(document.timeline.currentTime);
  const at = Number(source.currentTime) - (effect.getTiming().delay ?? 0);
  source.pause();
  const made = target.animate(keyframes, {
    ...timing,
    pseudoElement: effect.pseudoElement ?? undefined,
  });
  made.startTime = stepEdge(now) - Math.round(at / STEP_MS) * STEP_MS;
  copies.set(source, made);
  source.addEventListener("cancel", () => drop(source), { once: true });
}

function sync(): void {
  if (holidayHeld()) {
    return;
  }
  for (const source of [...copies.keys()]) {
    if (!endlessDecoration(source) || source.playState !== "paused") {
      drop(source);
      if (source.playState === "paused") {
        source.play();
      }
    }
  }
  for (const a of document.getAnimations()) {
    if (a.playState === "running" && endlessDecoration(a)) {
      drop(a);
      copy(a);
    }
  }
}

function holdCopies(held: boolean): void {
  const edge = stepEdge(Number(document.timeline.currentTime));
  for (const made of copies.values()) {
    if (held) {
      made.pause();
    } else {
      made.startTime =
        edge - Math.round(Number(made.currentTime) / STEP_MS) * STEP_MS;
    }
  }
}

// Decorations that neither the clock nor a copy drives run by themselves.
let pausedByHold: Animation[] = [];

function pauseRunning(): void {
  for (const a of document.getAnimations?.() ?? []) {
    if (a.playState === "running" && endlessDecoration(a)) {
      a.pause();
      pausedByHold.push(a);
    }
  }
}

function onStartWhileHeld(event: AnimationEvent): void {
  if (decorationName(event.animationName)) {
    pauseRunning();
  }
}

onHolidayHold((held) => {
  if (held) {
    pauseRunning();
    document.addEventListener("animationstart", onStartWhileHeld);
    return;
  }
  document.removeEventListener("animationstart", onStartWhileHeld);
  for (const a of pausedByHold) {
    // Cancelled meanwhile by a style change: playing it would revive it.
    if (a.playState === "paused") {
      a.play();
    }
  }
  pausedByHold = [];
});

let holders = 0;
let stopWatching: (() => void) | undefined;

function watch(): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const queue = () => {
    timer ??= setTimeout(() => {
      timer = undefined;
      sync();
    });
  };
  const onStart = (event: AnimationEvent) => {
    if (decorationName(event.animationName)) {
      queue();
    }
  };
  document.addEventListener("animationstart", onStart);
  // A motion setting retimes a running CSS animation without any event.
  const motion = new MutationObserver(queue);
  motion.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["class"],
  });
  sync();
  const stopHolding = onHolidayHold((held) => {
    holdCopies(held);
    sync();
  });
  return () => {
    stopHolding();
    document.removeEventListener("animationstart", onStart);
    motion.disconnect();
    clearTimeout(timer);
    for (const source of [...copies.keys()]) {
      drop(source);
      if (source.playState === "paused") {
        source.play();
      }
    }
  };
}

/** Keep the endless holiday CSS animations stepped by the compositor until the returned function runs. */
export function stepDecorations(): () => void {
  if (!compositorSteps()) {
    return () => undefined;
  }
  holders++;
  stopWatching ??= watch();
  let held = true;
  return () => {
    if (!held) {
      return;
    }
    held = false;
    if (--holders === 0) {
      stopWatching?.();
      stopWatching = undefined;
    }
  };
}
