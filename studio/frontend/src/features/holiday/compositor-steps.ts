// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// One 15 fps grid: out-of-phase steps each redraw the window.

import { softwareCompositing } from "../chat-background/software-compositing.ts";
import { isBlink } from "./canvas-2d.ts";
import { holidayHeld, onHolidayHold } from "./hold.ts";

export const STEP_MS = 1000 / 15;
const HALF_VSYNC_MS = 1000 / 120;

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

// Half a vsync off, so rounding cannot split a step.
function gridOrigin(): number {
  origin ??= Number(document.timeline.currentTime) + HALF_VSYNC_MS;
  return origin;
}

export function stepEdge(now: number): number {
  const from = gridOrigin();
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

export function wholeRounds(duration: number): number {
  for (let n = 1; n <= 10; n++) {
    const steps = (duration * n) / STEP_MS;
    if (Math.abs(steps - Math.round(steps)) < 0.01) {
      return n;
    }
  }
  return 1;
}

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

// Keep the paused source: palette or motion changes cancel it.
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
    // A style change may have cancelled it; playing would revive it.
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
  // Motion settings retime running CSS animations with no event.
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
