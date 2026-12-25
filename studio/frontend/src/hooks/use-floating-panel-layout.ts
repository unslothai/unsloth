// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMonitorFrameStore } from "@/features/settings/stores/monitor-frame-store";
import {
  type FrameBox,
  type PanelIntent,
  type PanelResizeOptions,
  type ResizeEdges,
  desiredPanelHeight,
  readPanelWidth,
  resizedWidth,
  clearPanelIntent,
  isDegenerateBox,
  liftAboveObstacle,
  nudgeDelta,
  placeAxis,
  readPanelIntent,
  snapsToAnchor,
  storePanelIntent,
} from "@/hooks/floating-panel-position";
import {
  type KeyboardEvent,
  type PointerEvent,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

interface MonitorLayout {
  left: number;
  top: number;
  minWidth: number;
  minHeight: number;
  maxWidth: number;
  maxHeight: number;
}

interface DragSession {
  pointerId: number;
  startX: number;
  startY: number;
  left: number;
  top: number;
  maxLeft: number;
  maxTop: number;
  constraintsWidth: number;
  constraintsHeight: number;
  baseLeft: number;
  baseTop: number;
}

const OBSTACLE_GAP_PX = 8;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function sameLayout(a: MonitorLayout, b: MonitorLayout): boolean {
  return (
    a.left === b.left &&
    a.top === b.top &&
    a.minWidth === b.minWidth &&
    a.minHeight === b.minHeight &&
    a.maxWidth === b.maxWidth &&
    a.maxHeight === b.maxHeight
  );
}

// Lift the maxWidth cap for one measurement so an anchored panel can widen again.
function naturalWidth(monitor: HTMLDivElement): number {
  const capped = monitor.style.maxWidth;
  monitor.style.maxWidth = "none";
  const width = monitor.getBoundingClientRect().width;
  monitor.style.maxWidth = capped;
  return width;
}

interface ResizeSession {
  pointerId: number;
  startX: number;
  startY: number;
  left: number;
  top: number;
  width: number;
  height: number;
  constraintsWidth: number;
  constraintsHeight: number;
  hx: -1 | 1;
  vy: -1 | 1;
  edges: ResizeEdges;
  moved: boolean;
  last: { width: number; left: number; top: number };
}

export function useFloatingPanelLayout(
  constraintsElement: HTMLDivElement | null,
  narrowed: boolean,
  hidden: boolean,
  initialPlacement?: (
    size: { width: number; height: number },
    bounds: DOMRect,
  ) => { left: number; top: number },
  storageKey?: string,
  restingObstacle?: FrameBox | null,
  resize?: PanelResizeOptions,
) {
  // Per instance: a panel unmounting mid-exit clears only its own frame.
  const publisher = useMemo(() => ({}), []);
  const monitorRef = useRef<HTMLDivElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const dragSessionRef = useRef<DragSession | null>(null);
  // User's spot, never rewritten by a clamp.
  const [storedIntent] = useState(() => readPanelIntent(storageKey));
  const intentRef = useRef<PanelIntent>(storedIntent ?? { left: null, top: null });
  const preferredWidthRef = useRef<number | null>(null);
  const preferredHeightRef = useRef<number | null>(null);
  const surfaceWidthRef = useRef(0);
  const narrowedRef = useRef(narrowed);
  const hiddenRef = useRef(hidden);
  const remeasureRef = useRef(0);
  const [layout, setLayout] = useState<MonitorLayout | null>(null);
  const reconcileRef = useRef<(() => void) | null>(null);
  const initialPlacementRef = useRef(initialPlacement);
  const initializedRef = useRef(false);
  const obstacleRef = useRef(restingObstacle ?? null);
  const restRef = useRef({ left: 0, top: 0, maxLeft: 0, maxTop: 0 });
  const resizeRef = useRef(resize);
  const resizeSessionRef = useRef<ResizeSession | null>(null);
  const [width, setWidth] = useState<number | null>(() => readPanelWidth(resize));
  const widthRef = useRef(width);
  if (resize) {
    preferredWidthRef.current = resize.minWidth;
  }

  useLayoutEffect(() => {
    const monitor = monitorRef.current;
    const constraints = constraintsElement;
    if (!(monitor && constraints)) {
      return;
    }
    // Next frame: a style write during ResizeObserver delivery trips Firefox's loop check.
    const scheduleWidthRemeasure = (surfaceWidth: number) => {
      if (surfaceWidth === surfaceWidthRef.current) {
        return;
      }
      surfaceWidthRef.current = surfaceWidth;
      if (resizeRef.current || monitor.style.width || remeasureRef.current) {
        return;
      }
      remeasureRef.current = requestAnimationFrame(() => {
        remeasureRef.current = 0;
        preferredWidthRef.current = naturalWidth(monitor);
        reconcileGeometry();
      });
    };

    const reconcileGeometry = () => {
      const constraintsBox = constraints.getBoundingClientRect();
      if (isDegenerateBox(constraintsBox)) {
        return;
      }
      const monitorBox = monitor.getBoundingClientRect();
      const desiredHeight = desiredPanelHeight(
        monitorBox.height,
        scrollRef.current,
        contentRef.current,
      );

      scheduleWidthRemeasure(constraintsBox.width);
      const desiredWidth = Math.max(
        resizeRef.current
          ? (widthRef.current ?? resizeRef.current.defaultWidth())
          : monitorBox.width,
        preferredWidthRef.current ?? monitorBox.width,
      );

      if (!monitor.style.height) {
        preferredHeightRef.current = desiredHeight;
      }

      const width = Math.min(desiredWidth, constraintsBox.width);
      const height = Math.min(
        monitor.style.height ? monitorBox.height : desiredHeight,
        constraintsBox.height,
      );
      const maxLeft = Math.max(0, constraintsBox.width - width);
      const maxTop = Math.max(0, constraintsBox.height - height);
      const session = dragSessionRef.current;
      if (resizeSessionRef.current) {
        // Mid-resize the resize handler owns position; only refresh the content floor.
        preferredHeightRef.current = desiredHeight;
        return;
      }
      // Mid-drag the pointer owns the spot: the measured box can be a frame behind it.
      let left = session
        ? clamp(session.left, 0, maxLeft)
        : placeAxis(intentRef.current.left, maxLeft);
      let top = session
        ? clamp(session.top, 0, maxTop)
        : placeAxis(intentRef.current.top, maxTop);
      // Obstacle avoidance applies to the first placement only, and a remembered spot wins.
      if (
        !initializedRef.current &&
        initialPlacementRef.current &&
        storedIntent === null
      ) {
        const initial = initialPlacementRef.current(
          { width, height },
          constraintsBox,
        );
        left = clamp(initial.left, 0, maxLeft);
        top = clamp(initial.top, 0, maxTop);
        intentRef.current = { left, top };
      }
      initializedRef.current = true;

      const bottomTop = (atLeft: number) => {
        const lifted = liftAboveObstacle(
          {
            left: constraintsBox.left + atLeft,
            top: constraintsBox.top + maxTop,
            width,
            height,
          },
          obstacleRef.current,
          OBSTACLE_GAP_PX,
        );
        return lifted === null
          ? maxTop
          : clamp(lifted - constraintsBox.top, 0, maxTop);
      };
      restRef.current = {
        left: maxLeft,
        top: bottomTop(maxLeft),
        maxLeft,
        maxTop,
      };
      if (!session && intentRef.current.top === null) {
        top = bottomTop(left);
      }

      if (session) {
        session.left = left;
        session.top = top;
        session.maxLeft = maxLeft;
        session.maxTop = maxTop;
        session.constraintsWidth = constraintsBox.width;
        session.constraintsHeight = constraintsBox.height;
      }

      if (!hiddenRef.current) {
        useMonitorFrameStore.getState().setFrame(publisher, {
          left: monitorBox.left,
          top: monitorBox.top,
          right: monitorBox.right,
          bottom: monitorBox.bottom,
        });
      }

      if (!session) {
        const clampedMaxHeight = Math.max(0, constraintsBox.height - top);
        const clampedMinHeight = Math.min(
          preferredHeightRef.current ?? monitorBox.height,
          clampedMaxHeight,
        );
        const inlineMinHeight = Number.parseFloat(monitor.style.minHeight);
        if (Number.isFinite(inlineMinHeight) && inlineMinHeight > clampedMaxHeight + 0.5) {
          monitor.style.minHeight = `${clampedMinHeight}px`;
        }
      }

      setLayout((current) => {
        // Mid-drag the measured box includes the transform; finishDrag commits instead.
        const held = session && current ? current : null;
        const restLeft = held?.left ?? left;
        const restTop = held?.top ?? top;
        const nextMaxHeight = Math.max(0, constraintsBox.height - restTop);
        const next = {
          left: restLeft,
          top: restTop,
          minWidth: preferredWidthRef.current ?? monitorBox.width,
          minHeight: Math.min(
            preferredHeightRef.current ?? monitorBox.height,
            nextMaxHeight,
          ),
          maxWidth: constraintsBox.width - restLeft,
          maxHeight: nextMaxHeight,
        };
        return current && sameLayout(current, next) ? current : next;
      });
    };

    reconcileRef.current = reconcileGeometry;
    reconcileGeometry();
    const observer = new ResizeObserver(reconcileGeometry);
    observer.observe(constraints);
    observer.observe(monitor);
    if (contentRef.current) {
      observer.observe(contentRef.current);
    }
    return () => {
      observer.disconnect();
      reconcileRef.current = null;
      useMonitorFrameStore.getState().clearFrame(publisher);
      if (remeasureRef.current) {
        cancelAnimationFrame(remeasureRef.current);
        remeasureRef.current = 0;
      }
    };
  }, [constraintsElement, publisher, storedIntent]);

  // A hidden panel must not publish a frame others dodge.
  useLayoutEffect(() => {
    hiddenRef.current = hidden;
    if (hidden) {
      useMonitorFrameStore.getState().clearFrame(publisher);
    }
  }, [hidden, publisher]);

  useLayoutEffect(() => {
    obstacleRef.current = restingObstacle ?? null;
    if (!dragSessionRef.current) {
      reconcileRef.current?.();
    }
  }, [restingObstacle]);

  useLayoutEffect(() => {
    if (narrowedRef.current === narrowed) {
      return;
    }
    narrowedRef.current = narrowed;
    if (!narrowed) {
      reconcileRef.current?.();
    }
  }, [narrowed]);

  // Position-only changes fire no ResizeObserver, so republish per committed layout.
  useLayoutEffect(() => {
    void layout;
    const monitor = monitorRef.current;
    if (!(monitor && constraintsElement) || hiddenRef.current) {
      return;
    }
    const box = monitor.getBoundingClientRect();
    useMonitorFrameStore.getState().setFrame(publisher, {
      left: box.left,
      top: box.top,
      right: box.right,
      bottom: box.bottom,
    });
  }, [layout, constraintsElement, publisher, hidden]);

  function startDrag(event: PointerEvent<HTMLDivElement>) {
    const monitor = monitorRef.current;
    if (
      event.button !== 0 ||
      !(monitor && constraintsElement) ||
      dragSessionRef.current ||
      resizeSessionRef.current
    ) {
      return;
    }

    event.preventDefault();
    const constraintsBox = constraintsElement.getBoundingClientRect();
    const monitorBox = monitor.getBoundingClientRect();
    const left = monitorBox.left - constraintsBox.left;
    const top = monitorBox.top - constraintsBox.top;

    // Sync inline size where max-width/height clipped a native resize; a state-held width is left alone.
    const inlineWidth = Number.parseFloat(monitor.style.width);
    const inlineHeight = Number.parseFloat(monitor.style.height);
    if (
      !resizeRef.current &&
      Number.isFinite(inlineWidth) &&
      Math.abs(inlineWidth - monitorBox.width) > 0.5
    ) {
      monitor.style.width = `${monitorBox.width}px`;
    }
    if (
      Number.isFinite(inlineHeight) &&
      Math.abs(inlineHeight - monitorBox.height) > 0.5
    ) {
      monitor.style.height = `${monitorBox.height}px`;
    }

    dragSessionRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      left,
      top,
      maxLeft: Math.max(0, constraintsBox.width - monitorBox.width),
      maxTop: Math.max(0, constraintsBox.height - monitorBox.height),
      constraintsWidth: constraintsBox.width,
      constraintsHeight: constraintsBox.height,
      baseLeft: left,
      baseTop: top,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  // A transform, never left/top: those re-layout and re-sample the backdrop blur.
  function paintDrag() {
    const session = dragSessionRef.current;
    const monitor = monitorRef.current;
    if (!(session && monitor)) {
      return;
    }
    monitor.style.transform = `translate3d(${session.left - session.baseLeft}px, ${
      session.top - session.baseTop
    }px, 0)`;
  }

  function updateDrag(event: PointerEvent<HTMLDivElement>) {
    const session = dragSessionRef.current;
    if (!session || session.pointerId !== event.pointerId) {
      return;
    }

    // From the grab point, not the last move: an edge clamp must not eat the overshoot, or the grip
    // slides off the pointer when it comes back.
    session.left = clamp(
      session.baseLeft + event.clientX - session.startX,
      0,
      session.maxLeft,
    );
    session.top = clamp(
      session.baseTop + event.clientY - session.startY,
      0,
      session.maxTop,
    );
    // Paint now: a rAF left the card a frame behind a fast pointer.
    paintDrag();
  }

  function finishDrag(event: PointerEvent<HTMLDivElement>) {
    const session = dragSessionRef.current;
    if (session?.pointerId !== event.pointerId) {
      return;
    }
    const {
      left,
      top,
      baseLeft,
      baseTop,
      constraintsWidth,
      constraintsHeight,
    } = session;
    dragSessionRef.current = null;
    const rest = restRef.current;
    if (
      (left !== baseLeft || top !== baseTop) &&
      snapsToAnchor(
        { left, top },
        rest,
        { left: rest.maxLeft, top: rest.maxTop },
      )
    ) {
      const monitor = monitorRef.current;
      if (monitor) monitor.style.transform = "";
      resetPosition();
      return;
    }
    if (left !== baseLeft || top !== baseTop) {
      const intent = intentRef.current;
      intentRef.current = {
        left: left !== baseLeft ? left : intent.left,
        top: top !== baseTop ? top : intent.top,
      };
      storePanelIntent(storageKey, intentRef.current);
    }
    // Write the node before state so the handoff never flashes the start position.
    const monitor = monitorRef.current;
    if (monitor) {
      monitor.style.left = `${left}px`;
      monitor.style.top = `${top}px`;
      monitor.style.transform = "";
    }
    setLayout((current) =>
      !current || (current.left === left && current.top === top)
        ? current
        : {
            ...current,
            left,
            top,
            maxWidth: constraintsWidth - left,
            maxHeight: constraintsHeight - top,
          },
    );
  }

  function commitPosition(left: number, top: number, constraints: DOMRect) {
    const monitor = monitorRef.current;
    if (monitor) {
      monitor.style.left = `${left}px`;
      monitor.style.top = `${top}px`;
    }
    setLayout((current) =>
      !current || (current.left === left && current.top === top)
        ? current
        : {
            ...current,
            left,
            top,
            maxWidth: constraints.width - left,
            maxHeight: constraints.height - top,
          },
    );
  }

  function resetPosition() {
    intentRef.current = { left: null, top: null };
    clearPanelIntent(storageKey);
    reconcileRef.current?.();
  }

  function nudge(event: KeyboardEvent<HTMLElement>): boolean {
    const delta = nudgeDelta(event.key, event.shiftKey);
    const monitor = monitorRef.current;
    if (
      !(delta && monitor && constraintsElement) ||
      dragSessionRef.current ||
      resizeSessionRef.current
    ) {
      return false;
    }
    event.preventDefault();
    const constraintsBox = constraintsElement.getBoundingClientRect();
    const monitorBox = monitor.getBoundingClientRect();
    const left = clamp(
      monitorBox.left - constraintsBox.left + delta.dx,
      0,
      Math.max(0, constraintsBox.width - monitorBox.width),
    );
    const top = clamp(
      monitorBox.top - constraintsBox.top + delta.dy,
      0,
      Math.max(0, constraintsBox.height - monitorBox.height),
    );
    // Only the moved axis becomes absolute: a null axis stays anchored to the far edge, as after a drag.
    const previous = intentRef.current;
    intentRef.current = {
      left: delta.dx !== 0 ? left : previous.left,
      top: delta.dy !== 0 ? top : previous.top,
    };
    storePanelIntent(storageKey, intentRef.current);
    commitPosition(left, top, constraintsBox);
    return true;
  }


  function startResize(event: PointerEvent<HTMLElement>, edges: ResizeEdges) {
    const monitor = monitorRef.current;
    const options = resizeRef.current;
    if (
      event.button !== 0 ||
      !(monitor && constraintsElement && options) ||
      dragSessionRef.current ||
      resizeSessionRef.current
    ) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    const constraintsBox = constraintsElement.getBoundingClientRect();
    const box = monitor.getBoundingClientRect();
    const intent = intentRef.current;
    resizeSessionRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      left: box.left - constraintsBox.left,
      top: box.top - constraintsBox.top,
      width: box.width,
      height: box.height,
      constraintsWidth: constraintsBox.width,
      constraintsHeight: constraintsBox.height,
      hx: edges.x !== 0 ? edges.x : intent.left === null ? -1 : 1,
      vy: edges.y !== 0 ? edges.y : intent.top === null ? -1 : 1,
      edges,
      moved: false,
      last: {
        width: box.width,
        left: box.left - constraintsBox.left,
        top: box.top - constraintsBox.top,
      },
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function updateResize(event: PointerEvent<HTMLElement>) {
    const session = resizeSessionRef.current;
    const monitor = monitorRef.current;
    const options = resizeRef.current;
    if (!(session && monitor && options) || session.pointerId !== event.pointerId) {
      return;
    }
    const right = session.left + session.width;
    const bottom = session.top + session.height;
    const room = session.hx === -1 ? right : session.constraintsWidth - session.left;
    const next = resizedWidth(session, event.clientX - session.startX, {
      min: options.minWidth,
      max: Math.min(options.maxWidth, room),
    });
    if (!session.moved && Math.abs(next - session.width) < 0.5) {
      return;
    }
    session.moved = true;
    let width = next;
    let left = session.hx === -1 ? right - width : session.left;
    // Write the node first: motion.div style lands a frame late, and text rewraps at the new width.
    monitor.style.maxWidth = `${session.constraintsWidth - left}px`;
    monitor.style.width = `${width}px`;
    monitor.style.left = `${left}px`;
    let height = desiredPanelHeight(
      monitor.offsetHeight,
      scrollRef.current,
      contentRef.current,
    );
    let top = clamp(
      session.vy === -1 ? bottom - height : session.top,
      0,
      Math.max(0, session.constraintsHeight - height),
    );
    let maxHeight = Math.max(0, session.constraintsHeight - top);
    if (options.constrainWidthForHeight) {
      const horizontalMax = Math.min(options.maxWidth, room);
      for (let pass = 0; pass < 2 && height > maxHeight && width > session.width; pass += 1) {
        const constrained = options.constrainWidthForHeight({
          width,
          startWidth: session.width,
          naturalHeight: height,
          availableHeight: maxHeight,
          minWidth: options.minWidth,
          maxWidth: horizontalMax,
        });
        if (!(constrained < width)) {
          break;
        }
        width = constrained;
        left = session.hx === -1 ? right - width : session.left;
        monitor.style.maxWidth = `${session.constraintsWidth - left}px`;
        monitor.style.width = `${width}px`;
        monitor.style.left = `${left}px`;
        height = desiredPanelHeight(
          monitor.offsetHeight,
          scrollRef.current,
          contentRef.current,
        );
        top = clamp(
          session.vy === -1 ? bottom - height : session.top,
          0,
          Math.max(0, session.constraintsHeight - height),
        );
        maxHeight = Math.max(0, session.constraintsHeight - top);
      }
    }
    const minHeight = Math.min(height, maxHeight);
    monitor.style.top = `${top}px`;
    monitor.style.minHeight = `${minHeight}px`;
    monitor.style.maxHeight = `${maxHeight}px`;
    session.last = { width, left, top };
    widthRef.current = width;
    setWidth(width);
    setLayout((current) =>
      current
        ? {
            ...current,
            left,
            top,
            minHeight,
            maxWidth: session.constraintsWidth - left,
            maxHeight,
          }
        : current,
    );
  }

  function finishResize(event: PointerEvent<HTMLElement>) {
    const session = resizeSessionRef.current;
    const options = resizeRef.current;
    if (!(session && options) || session.pointerId !== event.pointerId) {
      return;
    }
    resizeSessionRef.current = null;
    // A click (or the double-click that resets) must not turn an anchored corner into a fixed spot.
    if (session.moved) {
      const { width: last, left, top } = session.last;
      const previous = intentRef.current;
      intentRef.current = {
        left: previous.left === null && session.hx === -1 ? null : left,
        top: previous.top === null && session.vy === -1 ? null : top,
      };
      storePanelIntent(storageKey, intentRef.current);
      try {
        localStorage.setItem(options.storageKey, String(Math.round(last)));
      } catch {
        // Storage blocked: the width still applies this session.
      }
    }
    reconcileRef.current?.();
  }

  function resetWidth() {
    const options = resizeRef.current;
    if (!options) return;
    try {
      localStorage.removeItem(options.storageKey);
    } catch {
      // Nothing stored.
    }
    widthRef.current = null;
    setWidth(null);
    reconcileRef.current?.();
  }

  return {
    publisher,
    monitorRef,
    scrollRef,
    contentRef,
    layout,
    startDrag,
    updateDrag,
    finishDrag,
    resetPosition,
    nudge,
    width,
    startResize,
    updateResize,
    finishResize,
    resetWidth,
  };
}
