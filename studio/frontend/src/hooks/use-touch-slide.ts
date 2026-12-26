// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ChangeEvent, type PointerEvent, type PointerEventHandler, useLayoutEffect, useRef } from "react";
import { flushSync } from "react-dom";

type PointerHandlers<E extends Element> = {
  onPointerDown?: PointerEventHandler<E>;
  onPointerMove?: PointerEventHandler<E>;
  onPointerUp?: PointerEventHandler<E>;
  onPointerCancel?: PointerEventHandler<E>;
};

// Just past the 15 px at which desktop Chrome picks a direction, so that it has picked first.
const TOUCH_SLOP_PX = 16;
const SCROLL_REST_MS = 100;

const scrolledAt = new WeakMap<EventTarget, number>();
if (typeof document !== "undefined") {
  document.addEventListener(
    "scroll",
    (event) => event.target && scrolledAt.set(event.target, event.timeStamp),
    { capture: true, passive: true },
  );
}

// A touch that stops a flick arrives as a tap.
function stoppedScroll(down: PointerEvent<Element>): boolean {
  for (let node: Node | null = down.target as Node; node; node = node.parentNode) {
    if ((scrolledAt.get(node) ?? -Infinity) > down.timeStamp - SCROLL_REST_MS) return true;
  }
  return false;
}

// A touch reaches `handlers` once it is a tap or a drag along the slider, never when it scrolls.
export function useTouchSlide<E extends Element>(handlers: PointerHandlers<E>, vertical = false) {
  const latest = useRef(handlers);
  useLayoutEffect(() => {
    latest.current = handlers;
  });
  // Touches held back; null once one went across the slider.
  const held = useRef(new Map<number, PointerEvent<E> | null>());
  const press = (down: PointerEvent<E>, event: PointerEvent<E>) => {
    held.current.delete(down.pointerId);
    flushSync(() => {
      latest.current.onPointerDown?.(down);
      if (event.clientX !== down.clientX || event.clientY !== down.clientY) latest.current.onPointerMove?.(event);
    });
  };
  return {
    onPointerDown: (event: PointerEvent<E>) => {
      if (event.pointerType === "touch") held.current.set(event.pointerId, event);
      else handlers.onPointerDown?.(event);
    },
    onPointerMove: (event: PointerEvent<E>) => {
      const down = held.current.get(event.pointerId);
      if (down === null) return;
      if (down) {
        const x = Math.abs(event.clientX - down.clientX);
        const y = Math.abs(event.clientY - down.clientY);
        if (Math.max(x, y) < TOUCH_SLOP_PX) return;
        // On a tie the browser scrolls.
        if (vertical ? x >= y : y >= x) held.current.set(event.pointerId, null);
        else press(down, event);
        return;
      }
      latest.current.onPointerMove?.(event);
    },
    onPointerUp: (event: PointerEvent<E>) => {
      const down = held.current.get(event.pointerId);
      held.current.delete(event.pointerId);
      if (down === null || (down && stoppedScroll(down))) return;
      if (down) press(down, event);
      latest.current.onPointerUp?.(event);
    },
    onPointerCancel: (event: PointerEvent<E>) => {
      if (held.current.delete(event.pointerId)) return;
      // A drag cut short keeps the value it reached.
      if (event.pointerType === "touch") handlers.onPointerUp?.(event);
      else handlers.onPointerCancel?.(event);
    },
  };
}

// A native range takes a touch by itself, so what it reports waits until the touch is let through.
export function useTouchRange(onValue: (value: number) => void) {
  const waiting = useRef<{ value?: number } | null>(null);
  const slide = useTouchSlide<HTMLInputElement>({
    onPointerDown: () => {
      const value = waiting.current?.value;
      waiting.current = null;
      if (value !== undefined) onValue(value);
    },
  });
  const finish = () => {
    waiting.current = null;
  };
  return {
    ...slide,
    onPointerDown: (event: PointerEvent<HTMLInputElement>) => {
      waiting.current = event.pointerType === "touch" ? {} : null;
      slide.onPointerDown(event);
    },
    // React put the range back to its value, so a finger that returns there reports nothing.
    onTouchMove: () => {
      if (waiting.current) waiting.current = {};
    },
    onTouchEnd: finish,
    onTouchCancel: finish,
    onChange: (event: ChangeEvent<HTMLInputElement>) => {
      const value = Number(event.currentTarget.value);
      if (waiting.current) waiting.current.value = value;
      else onValue(value);
    },
  };
}
