// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { prefersReducedMotion } from "@/features/settings/stores/appearance-custom-store";

// Transform-only: clip-path would repaint.

const SPRING = { stiffness: 500, damping: 35, mass: 0.5 };

const SPRING_CURVE: number[] = (() => {
  const curve: number[] = [];
  let offset = 1;
  let velocity = 0;
  while (curve.length < 2000) {
    curve.push(1 - offset);
    if (Math.abs(offset) < 0.002 && Math.abs(velocity) < 0.05) break;
    velocity +=
      ((-SPRING.stiffness * offset - SPRING.damping * velocity) / SPRING.mass) *
      0.001;
    offset += velocity * 0.001;
  }
  curve[curve.length - 1] = 1;
  return curve;
})();

const SLIDE_MS = SPRING_CURVE.length - 1;

const STOPS = [
  0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.36, 0.43, 0.5, 0.6,
  0.7, 0.85,
];

const FALLBACK = [0.22, 1, 0.36, 1] as const;

function bezierCurve(): number[] {
  const [x1, y1, x2, y2] = FALLBACK;
  const bezier = (a: number, b: number, t: number) =>
    3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t * t * b + t ** 3;
  const curve: number[] = [];
  for (let ms = 0; ms <= SLIDE_MS; ms++) {
    const x = ms / SLIDE_MS;
    let lo = 0;
    let hi = 1;
    for (let i = 0; i < 30; i++) {
      const t = (lo + hi) / 2;
      if (bezier(x1, x2, t) < x) lo = t;
      else hi = t;
    }
    curve.push(bezier(y1, y2, (lo + hi) / 2));
  }
  curve[SLIDE_MS] = 1;
  return curve;
}

const HAS_LINEAR =
  typeof CSS !== "undefined" &&
  !!CSS.supports?.("transition-timing-function", "linear(0, 1)");

const EASING = HAS_LINEAR
  ? `linear(0, ${STOPS.map(
      (at) =>
        `${SPRING_CURVE[Math.round(at * SLIDE_MS)].toFixed(3)} ${Math.round(at * 100)}%`,
    ).join(", ")}, 1)`
  : `cubic-bezier(${FALLBACK.join(", ")})`;

const CURVE = HAS_LINEAR ? SPRING_CURVE : bezierCurve();

function progressAt(ms: number): number {
  if (ms >= SLIDE_MS) return 1;
  return CURVE[Math.max(0, Math.round(ms))];
}

function now(): number {
  const time = document.timeline.currentTime;
  return typeof time === "number" ? time : performance.now();
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface PillState {
  track: HTMLElement;
  segment: HTMLElement;
  slide?: { dx: number; dy: number; dw: number; start: number };
}

const pills = new Map<string, PillState>();

function findTrack(segment: HTMLElement): HTMLElement {
  for (let node = segment.parentElement; node; node = node.parentElement) {
    if (getComputedStyle(node).isolation === "isolate") return node;
  }
  return segment.parentElement ?? segment;
}

/** Ignores transforms; only differences within one track are meaningful. */
function measure(segment: HTMLElement): Box {
  let x = segment.clientLeft;
  let y = segment.clientTop;
  for (
    let node: HTMLElement | null = segment;
    node;
    node = node.offsetParent as HTMLElement | null
  ) {
    x += node.offsetLeft;
    y += node.offsetTop;
  }
  return { x, y, w: segment.clientWidth, h: segment.clientHeight };
}

function slide(
  root: HTMLElement,
  w: number,
  h: number,
  dx: number,
  dy: number,
  dw: number,
) {
  const [shadow, startCap, strip, endCap] = Array.from(
    root.children,
  ) as HTMLElement[];
  // Tucks 1px under caps to hide the seam; deeper, square corners poke out.
  const r = h / 2;
  const inner = w - 2 * r + 2;
  const resize =
    endCap && Math.abs(dw) >= 0.5 && Math.min(w, w + dw) > 2 * r + 1;
  // Held until cleanup so pieces never flash their rest state.
  const timing = {
    duration: SLIDE_MS,
    easing: EASING,
    fill: resize ? ("forwards" as const) : ("none" as const),
  };
  const animations = [
    root.animate(
      [{ transform: `translate(${dx}px, ${dy}px)` }, { transform: "none" }],
      timing,
    ),
  ];
  if (resize) {
    root.style.setProperty("background-color", "transparent", "important");
    root.style.setProperty("box-shadow", "none", "important");
    shadow.style.width = `${w}px`;
    shadow.style.setProperty("background-color", "transparent", "important");
    shadow.style.display = "block";
    startCap.style.width = `${r}px`;
    strip.style.left = `${r - 1}px`;
    strip.style.width = `${inner}px`;
    endCap.style.width = `${r}px`;
    for (const piece of [startCap, strip, endCap]) {
      piece.style.setProperty("box-shadow", "none", "important");
      piece.style.display = "block";
    }
    animations.push(
      shadow.animate(
        [{ transform: `scaleX(${(w + dw) / w})` }, { transform: "none" }],
        timing,
      ),
      strip.animate(
        [
          { transform: `scaleX(${(inner + dw) / inner})` },
          { transform: "none" },
        ],
        timing,
      ),
      endCap.animate(
        [{ transform: `translateX(${dw}px)` }, { transform: "none" }],
        timing,
      ),
    );
  }
  // One start time keeps move and resize in step.
  const start = document.timeline.currentTime;
  for (const animation of animations) animation.startTime = start;
  if (!resize) return;
  Promise.all(animations.map((animation) => animation.finished)).then(
    () => {
      root.style.removeProperty("background-color");
      root.style.removeProperty("box-shadow");
      for (const piece of [shadow, startCap, strip, endCap]) {
        piece.style.display = "none";
      }
      for (const animation of animations) animation.cancel();
    },
    () => {},
  );
}

function place(group: string, root: HTMLElement, segment: HTMLElement) {
  const track = findTrack(segment);
  const state: PillState = { track, segment };
  const prev = pills.get(group);
  for (const [key, other] of pills) {
    if (!other.track.isConnected) pills.delete(key);
  }
  pills.set(group, state);
  if (
    !prev ||
    prev.track !== track ||
    !prev.segment.isConnected ||
    prefersReducedMotion()
  ) {
    return;
  }
  const from = measure(prev.segment);
  const to = measure(segment);
  if (!from.w || !to.w) return;
  const time = now();
  const remaining = prev.slide ? 1 - progressAt(time - prev.slide.start) : 0;
  const dx = from.x + (prev.slide?.dx ?? 0) * remaining - to.x;
  const dy = from.y + (prev.slide?.dy ?? 0) * remaining - to.y;
  const dw = from.w + (prev.slide?.dw ?? 0) * remaining - to.w;
  if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5 && Math.abs(dw) < 0.5) return;
  state.slide = { dx, dy, dw, start: time };
  slide(root, to.w, to.h, dx, dy, dw);
}

export function watchSegmentedPill(group: string, root: HTMLElement) {
  const segment = root.parentElement ?? root;
  const observer = new ResizeObserver(() => {
    observer.disconnect();
    place(group, root, segment);
  });
  observer.observe(segment);
  return () => observer.disconnect();
}
