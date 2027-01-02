// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { ROW_DISTANT_ATTRIBUTE } from "@/components/assistant-ui/distant-rows";
import { isAutomaticRunStart } from "@/components/assistant-ui/automatic-run-start";
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
import { useAui, useAuiEvent } from "@assistant-ui/react";
import {
  type ReactNode,
  type RefCallback,
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useSyncExternalStore,
} from "react";

// 2px, not 1: HiDPI rounding can leave fractional gaps.
const AT_BOTTOM_THRESHOLD_PX = 2;
const RE_ATTACH_THRESHOLD_PX = 24;
const TOUCH_MOVE_THRESHOLD_PX = 4;
// Summed over events so 1px-per-event sources still detach.
const UPWARD_DETACH_THRESHOLD_PX = 2;
const SCROLL_KEY_WINDOW_MS = 500;
const FOLLOW_SETTLE_MS = 600;
const SETTLE_CHECK_MS = 100;
const STABILIZER_MAX_PX = 64;

export type ScrollToBottom = (behavior?: ScrollBehavior) => void;

type AutoScrollContextValue = {
  scrollToBottom: ScrollToBottom;
  getIsAtBottom: () => boolean;
  subscribe: (listener: () => void) => () => void;
  detachFromBottom: () => void;
  adjustForContentInsertedAbove: (deltaPx: number) => boolean;
  notifyContentResized: () => void;
};

const noopContext: AutoScrollContextValue = {
  scrollToBottom: () => {
    // ignore
  },
  getIsAtBottom: () => true,
  subscribe: () => () => {
    /* no-op */
  },
  detachFromBottom: () => {
    // ignore
  },
  adjustForContentInsertedAbove: () => false,
  notifyContentResized: () => undefined,
};

const AutoScrollContext = createContext<AutoScrollContextValue>(noopContext);

export function IntentAwareScrollProvider({
  value,
  children,
}: {
  value: AutoScrollContextValue;
  children: ReactNode;
}) {
  return (
    <AutoScrollContext.Provider value={value}>
      {children}
    </AutoScrollContext.Provider>
  );
}

export function useScrollThreadToBottom(): ScrollToBottom {
  return useContext(AutoScrollContext).scrollToBottom;
}

export function useAdjustForContentInsertedAbove(): (deltaPx: number) => boolean {
  return useContext(AutoScrollContext).adjustForContentInsertedAbove;
}

export function useDetachThreadFromBottom(): () => void {
  return useContext(AutoScrollContext).detachFromBottom;
}

export function useIsThreadAtBottom(): boolean {
  const ctx = useContext(AutoScrollContext);
  return useSyncExternalStore(ctx.subscribe, ctx.getIsAtBottom, () => true);
}

export function useIntentAwareAutoScroll(): {
  ref: RefCallback<HTMLElement>;
  context: AutoScrollContextValue;
} {
  const aui = useAui();
  const cleanupRef = useRef<(() => void) | null>(null);

  const userDetachedRef = useRef(false);
  const parkedRef = useRef(false);
  const followUntilRef = useRef(0);
  const runStartedHereRef = useRef(false);
  // runEnd fires before the last chunk commits.
  const runEndAtRef = useRef(Number.NEGATIVE_INFINITY);

  const isAtBottomRef = useRef(true);
  const listenersRef = useRef<Set<() => void>>(new Set());

  const scrollImplRef = useRef<ScrollToBottom>(() => {
    // ignore
  });
  const detachImplRef = useRef<() => void>(() => {
    // ignore
  });
  const adjustImplRef = useRef<(deltaPx: number) => void>(() => {
    // ignore
  });
  const tickRequestRef = useRef<() => void>(() => undefined);

  const getIsAtBottom = useCallback(() => isAtBottomRef.current, []);

  const subscribe = useCallback((listener: () => void) => {
    listenersRef.current.add(listener);
    return () => {
      listenersRef.current.delete(listener);
    };
  }, []);

  const setIsAtBottom = useCallback((value: boolean) => {
    if (isAtBottomRef.current === value) {
      return;
    }
    isAtBottomRef.current = value;
    for (const listener of listenersRef.current) {
      listener();
    }
  }, []);

  const scrollToBottom = useCallback<ScrollToBottom>((behavior) => {
    runStartedHereRef.current = false;
    scrollImplRef.current(behavior);
  }, []);

  const detachFromBottom = useCallback(() => {
    detachImplRef.current();
  }, []);

  const adjustForContentInsertedAbove = useCallback((deltaPx: number) => {
    adjustImplRef.current(deltaPx);
    return userDetachedRef.current;
  }, []);

  const notifyContentResized = useCallback(() => {
    tickRequestRef.current();
  }, []);

  const attach = useCallback(
    (el: HTMLElement, isRebind: boolean) => {
      let rafId: number | null = null;
      let settleTimer: number | null = null;
      let settleCheckDue = false;
      let layoutChanged = true;
      let lastScrollTop = el.scrollTop;
      let lastClientWidth = el.clientWidth;
      let lastClientHeight = el.clientHeight;
      let upwardAccumulator = 0;
      let touchStartY = 0;
      let scrollKeyAt = Number.NEGATIVE_INFINITY;
      let pointerHeld = false;
      let insertionRemainder = 0;
      let rowsToggledSinceScroll = false;
      let mutatedSinceScroll = false;

      const distanceFromBottom = (): number => {
        if (el.scrollHeight <= el.clientHeight) {
          return 0;
        }
        return el.scrollHeight - el.scrollTop - el.clientHeight;
      };
      let lastDistanceFromBottom = distanceFromBottom();
      let lastScrollHeight = el.scrollHeight;
      let lastStabilizerPx = 0;
      // A pin's own scroll event lands a frame later, after the page may have changed again.
      const syncScrollBaseline = (): void => {
        lastScrollTop = el.scrollTop;
        lastDistanceFromBottom = distanceFromBottom();
        lastScrollHeight = el.scrollHeight;
        lastStabilizerPx = stabilizerPx;
      };

      const atBottomStrict = (): boolean =>
        distanceFromBottom() <= AT_BOTTOM_THRESHOLD_PX;

      // Set on viewport: via the hidden host, WebKit restyled the whole thread.
      const setFollowing = (on: boolean): void => {
        el.toggleAttribute("data-aui-following", on);
      };

      // Without room above, detaching kills auto-follow.
      const canScrollUp = (): boolean => el.scrollTop > 0;

      const innerScrollWillConsumeUpward = (
        target: EventTarget | null,
      ): boolean => {
        let node =
          target instanceof Element ? (target as Element | null) : null;
        while (node && node !== el) {
          if (node.scrollTop > 0) {
            const { overflowY } = window.getComputedStyle(node);
            if (
              overflowY === "auto" ||
              overflowY === "scroll" ||
              overflowY === "overlay"
            ) {
              return true;
            }
          }
          node = node.parentElement;
        }
        return false;
      };

      let stabilizerPx = 0;
      let maxContentHeight = 0;
      // Spacer: viewport padding shrinks the sticky area, moving the turn rail.
      const stabilizerStyle = (): CSSStyleDeclaration | undefined =>
        el.querySelector<HTMLElement>(":scope > .aui-scroll-stabilizer")?.style;

      const releaseStabilizer = (): void => {
        if (stabilizerPx === 0) {
          return;
        }
        stabilizerPx = 0;
        stabilizerStyle()?.removeProperty("--aui-scroll-stabilizer");
      };

      const extendFollow = (): void => {
        if (userDetachedRef.current) {
          return;
        }
        followUntilRef.current = performance.now() + FOLLOW_SETTLE_MS;
      };

      const holdStill = (): boolean =>
        runStartedHereRef.current &&
        !useChatPreferencesStore.getState().autoScrollWhileGenerating &&
        (aui.thread().getState().isRunning ||
          performance.now() - runEndAtRef.current < FOLLOW_SETTLE_MS);

      const runSettling = (): boolean =>
        aui.thread.source != null &&
        (aui.thread().getState().isRunning ||
          performance.now() - runEndAtRef.current < FOLLOW_SETTLE_MS);

      const holdCeiling = (): number | null => {
        const rows = el.querySelectorAll<HTMLElement>("[data-role]");
        let reply: HTMLElement | null = null;
        let user: HTMLElement | null = null;
        for (let i = rows.length - 1; i >= 0 && !user; i--) {
          if (rows[i].dataset.role === "user") {
            user = rows[i];
          } else if (rows[i].dataset.role === "assistant") {
            reply = rows[i];
          }
        }
        if (!user || !reply) {
          return null;
        }
        const origin =
          el.getBoundingClientRect().top -
          el.scrollTop +
          (Number.parseFloat(getComputedStyle(el).paddingTop) || 0);
        return Math.max(
          0,
          user.getBoundingClientRect().top - origin,
          reply.getBoundingClientRect().top - origin - el.clientHeight / 2,
        );
      };

      const clearSettleCheck = (): void => {
        if (settleTimer !== null) {
          clearTimeout(settleTimer);
          settleTimer = null;
        }
        settleCheckDue = false;
      };

      let pendingInitialPin = false;

      const detach = (): void => {
        parkedRef.current = false;
        userDetachedRef.current = true;
        followUntilRef.current = 0;
        clearSettleCheck();
        releaseStabilizer();
        maxContentHeight = el.scrollHeight;
      };

      const parkIfHeld = (): boolean => {
        if (userDetachedRef.current || !holdStill()) {
          return false;
        }
        const ceiling = holdCeiling();
        if (ceiling === null || el.scrollHeight - el.clientHeight < ceiling) {
          return false;
        }
        pendingInitialPin = false;
        el.scrollTo({ top: ceiling, behavior: "instant" });
        detach();
        parkedRef.current = true;
        return true;
      };

      const requestTick = (): void => {
        if (rafId === null) {
          rafId = requestAnimationFrame(tick);
        }
      };
      tickRequestRef.current = requestTick;

      const scheduleSettleCheck = (): void => {
        if (settleTimer !== null) {
          return;
        }
        const remaining = followUntilRef.current - performance.now();
        if (remaining <= 0) {
          requestTick();
          return;
        }
        settleTimer = window.setTimeout(
          () => {
            settleTimer = null;
            settleCheckDue = true;
            requestTick();
          },
          Math.min(SETTLE_CHECK_MS, remaining),
        );
      };

      const tick = (): void => {
        rafId = null;
        const settling = settleCheckDue;
        settleCheckDue = false;
        parkIfHeld();
        if (pendingInitialPin && el.querySelector("[data-role]") !== null) {
          pendingInitialPin = false;
          if (el.scrollHeight > el.clientHeight) {
            parkedRef.current = false;
            userDetachedRef.current = false;
            extendFollow();
          }
        }
        const following =
          !userDetachedRef.current &&
          (settling || performance.now() < followUntilRef.current);

        if (following) {
          setFollowing(true);
          const scrollHeight = stabilize();
          const pinned = atBottomStrict();
          if (!pinned && scrollHeight > el.clientHeight) {
            el.scrollTo({ top: scrollHeight, behavior: "instant" });
          }
          syncScrollBaseline();
          setIsAtBottom(true);
          if (layoutChanged || !pinned) {
            layoutChanged = false;
            requestTick();
            return;
          }
          scheduleSettleCheck();
          return;
        }

        setFollowing(false);
        setIsAtBottom(atBottomStrict());
      };

      scrollImplRef.current = (behavior = "auto") => {
        parkedRef.current = false;
        userDetachedRef.current = false;
        followUntilRef.current = performance.now() + FOLLOW_SETTLE_MS;
        if (el.scrollHeight > el.clientHeight) {
          pendingInitialPin = false;
          el.scrollTo({ top: el.scrollHeight, behavior });
        }
        setIsAtBottom(true);
        requestTick();
      };

      detachImplRef.current = () => {
        detach();
        requestTick();
      };

      adjustImplRef.current = (deltaPx: number) => {
        if (!userDetachedRef.current) {
          insertionRemainder = 0;
          if (!parkIfHeld()) {
            extendFollow();
            pinIfFollowing(stabilize());
          }
        } else if (deltaPx !== 0) {
          const top = Math.max(0, Math.min(
            el.scrollTop + deltaPx + insertionRemainder,
            el.scrollHeight - el.clientHeight,
          ));
          el.scrollTo({ top, behavior: "instant" });
          // WebKit rounds scrollTop; carry the fraction over prepends.
          insertionRemainder = top - el.scrollTop;
        }
        // Resync without a scroll write too, or native anchoring's scroll may re-attach the user.
        lastScrollTop = el.scrollTop;
        lastDistanceFromBottom = distanceFromBottom();
        lastScrollHeight = el.scrollHeight;
        lastStabilizerPx = stabilizerPx;
      };

      const onWheel = (e: WheelEvent) => {
        if (
          e.deltaY < 0 &&
          canScrollUp() &&
          !innerScrollWillConsumeUpward(e.target)
        ) {
          pendingInitialPin = false;
          detach();
        }
      };

      const onKeyDown = (e: KeyboardEvent) => {
        if (
          e.defaultPrevented ||
          !(
            e.key === "ArrowUp" ||
            e.key === "PageUp" ||
            e.key === "Home" ||
            (e.key === " " && e.shiftKey)
          )
        ) {
          return;
        }
        const target = e.target instanceof HTMLElement ? e.target : null;
        if (
          target?.isContentEditable ||
          target?.closest("input, textarea, select")
        ) {
          return;
        }
        scrollKeyAt = performance.now();
      };

      const onPointerDown = () => {
        pointerHeld = true;
      };
      const onPointerUp = () => {
        pointerHeld = false;
      };

      const onTouchStart = (e: TouchEvent) => {
        touchStartY = e.touches[0]?.clientY ?? 0;
      };

      const onTouchMove = (e: TouchEvent) => {
        const y = e.touches[0]?.clientY ?? 0;
        if (
          y - touchStartY > TOUCH_MOVE_THRESHOLD_PX &&
          canScrollUp() &&
          !innerScrollWillConsumeUpward(e.target)
        ) {
          pendingInitialPin = false;
          detach();
        }
      };

      const onScroll = () => {
        const scrollTop = el.scrollTop;
        const clientWidth = el.clientWidth;
        const clientHeight = el.clientHeight;
        const sizeChanged =
          clientWidth !== lastClientWidth || clientHeight !== lastClientHeight;

        const delta = scrollTop - lastScrollTop;
        const distanceNow = distanceFromBottom();
        const scrollHeight = el.scrollHeight;

        // Resize-clamped scrollTop must not flip intent.
        if (sizeChanged) {
          upwardAccumulator = 0;
        } else if (delta > 0) {
          upwardAccumulator = 0;
          if (
            userDetachedRef.current &&
            distanceNow <= RE_ATTACH_THRESHOLD_PX &&
            !holdStill()
          ) {
            userDetachedRef.current = false;
            extendFollow();
          }
        } else if (delta < 0 && !userDetachedRef.current) {
          // Anchoring moves scrollTop: use bottom distance.
          const distanceDelta = distanceNow - lastDistanceFromBottom;
          const keyed =
            performance.now() - scrollKeyAt < SCROLL_KEY_WINDOW_MS;
          const clamped =
            lastDistanceFromBottom <= AT_BOTTOM_THRESHOLD_PX &&
            (scrollHeight !== lastScrollHeight ||
              stabilizerPx !== lastStabilizerPx ||
              rowsToggledSinceScroll ||
              // A card replaced by one of the same height; find in page jumps further.
              (mutatedSinceScroll &&
                -delta <= clientHeight / 4 &&
                runSettling())) &&
            !keyed &&
            !pointerHeld;
          if (
            distanceDelta > 0 &&
            !clamped &&
            (keyed || scrollHeight >= lastScrollHeight)
          ) {
            upwardAccumulator += distanceDelta;
            if (upwardAccumulator >= UPWARD_DETACH_THRESHOLD_PX) {
              pendingInitialPin = false;
              detach();
              upwardAccumulator = 0;
            }
          }
        }

        rowsToggledSinceScroll = false;
        mutatedSinceScroll = false;
        lastScrollTop = scrollTop;
        lastClientWidth = clientWidth;
        lastClientHeight = clientHeight;
        lastDistanceFromBottom = distanceNow;
        lastScrollHeight = scrollHeight;
        lastStabilizerPx = stabilizerPx;
        requestTick();
      };

      const stabilize = (): number => {
        const sh = el.scrollHeight;
        const currentContent = sh - stabilizerPx;
        // Hidden pages get no later frame to drop the spacer.
        if (el.ownerDocument.hidden) {
          maxContentHeight = currentContent;
          releaseStabilizer();
          return currentContent;
        }
        // Pad only around runs, or spacers stick under replies on open.
        const followActive =
          runSettling() &&
          !userDetachedRef.current &&
          performance.now() < followUntilRef.current;
        if (!followActive) {
          maxContentHeight = currentContent;
          return sh;
        }
        if (currentContent > maxContentHeight) {
          maxContentHeight = currentContent;
        }
        const shrink = maxContentHeight - currentContent;
        if (shrink > STABILIZER_MAX_PX) {
          maxContentHeight = currentContent;
          if (stabilizerPx !== 0) {
            stabilizerPx = 0;
            stabilizerStyle()?.removeProperty("--aui-scroll-stabilizer");
          }
          return currentContent;
        }
        const needed = Math.max(0, shrink);
        if (needed !== stabilizerPx) {
          stabilizerPx = needed;
          stabilizerStyle()?.setProperty("--aui-scroll-stabilizer", `${stabilizerPx}px`);
        }
        return currentContent + stabilizerPx;
      };

      const pinIfFollowing = (scrollHeight: number): void => {
        if (userDetachedRef.current) {
          return;
        }
        if (performance.now() >= followUntilRef.current) {
          return;
        }
        if (scrollHeight <= el.clientHeight) {
          return;
        }
        el.scrollTo({ top: scrollHeight, behavior: "instant" });
        syncScrollBaseline();
      };

      // Extend follow first so stabilize sees it active.
      const onLayoutChange = (): void => {
        layoutChanged = true;
        if (!parkIfHeld()) {
          extendFollow();
        }
        const scrollHeight = stabilize();
        pinIfFollowing(scrollHeight);
        requestTick();
      };

      const onMutation = (records: MutationRecord[]): void => {
        mutatedSinceScroll = true;
        if (records.some((record) => record.attributeName === ROW_DISTANT_ATTRIBUTE)) {
          rowsToggledSinceScroll = true;
        }
        if (el.ownerDocument.hidden) {
          onLayoutChange();
          return;
        }
        layoutChanged = true;
        if (!parkIfHeld()) {
          extendFollow();
        }
        requestTick();
      };

      const resizeObserver = new ResizeObserver(onLayoutChange);
      const mutationObserver = new MutationObserver(onMutation);
      const onViewportResize = onLayoutChange;

      // Pin only on fresh attach; React re-runs refs on unrelated renders.
      if (!isRebind) {
        userDetachedRef.current = false;
        parkedRef.current = false;

        extendFollow();
        if (el.scrollHeight > el.clientHeight) {
          el.scrollTo({ top: el.scrollHeight, behavior: "instant" });
        } else {
          pendingInitialPin = true;
        }
        setIsAtBottom(true);
      }
      requestTick();

      // Border box, or stabilizer padding writes echo as resizes.
      resizeObserver.observe(el, { box: "border-box" });
      mutationObserver.observe(el, {
        childList: true,
        subtree: true,
        characterData: true,
        // Excluding `style` avoids feedback loops.
        attributes: true,
        attributeFilter: [
          "class",
          "hidden",
          "aria-hidden",
          "aria-expanded",
          "data-state",
          ROW_DISTANT_ATTRIBUTE,
        ],
      });
      el.addEventListener("wheel", onWheel, { passive: true });
      el.addEventListener("touchstart", onTouchStart, { passive: true });
      el.addEventListener("touchmove", onTouchMove, { passive: true });
      el.addEventListener("scroll", onScroll, { passive: true });
      el.ownerDocument.addEventListener("keydown", onKeyDown, {
        passive: true,
      });
      el.addEventListener("pointerdown", onPointerDown, { passive: true });
      el.ownerDocument.addEventListener("pointerup", onPointerUp, true);
      el.ownerDocument.addEventListener("pointercancel", onPointerUp, true);
      // iOS keyboard changes fire only visualViewport resize.
      window.visualViewport?.addEventListener("resize", onViewportResize);

      const unsubscribePreferences = useChatPreferencesStore.subscribe(
        (state, prev) => {
          if (
            !parkedRef.current ||
            !state.autoScrollWhileGenerating ||
            prev.autoScrollWhileGenerating ||
            !aui.thread().getState().isRunning
          ) {
            return;
          }
          parkedRef.current = false;
          userDetachedRef.current = false;
          extendFollow();
          requestTick();
        },
      );

      return () => {
        unsubscribePreferences();
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        clearSettleCheck();
        setFollowing(false);
        resizeObserver.disconnect();
        mutationObserver.disconnect();
        el.removeEventListener("wheel", onWheel);
        el.removeEventListener("touchstart", onTouchStart);
        el.removeEventListener("touchmove", onTouchMove);
        el.removeEventListener("scroll", onScroll);
        el.ownerDocument.removeEventListener("keydown", onKeyDown);
        el.removeEventListener("pointerdown", onPointerDown);
        el.ownerDocument.removeEventListener("pointerup", onPointerUp, true);
        el.ownerDocument.removeEventListener("pointercancel", onPointerUp, true);
        window.visualViewport?.removeEventListener("resize", onViewportResize);
        scrollImplRef.current = () => {
          /* no viewport */
        };
        detachImplRef.current = () => {
          /* no viewport */
        };
        adjustImplRef.current = () => {
          /* no viewport */
        };
        tickRequestRef.current = () => undefined;
      };
    },
    [aui, setIsAtBottom],
  );

  const pinToBottom = useCallback((behavior: ScrollBehavior) => {
    userDetachedRef.current = false;
    scrollImplRef.current(behavior);
  }, []);

  useAuiEvent("thread.runStart", () => {
    runEndAtRef.current = Number.NEGATIVE_INFINITY;
    if (
      userDetachedRef.current &&
      !parkedRef.current &&
      isAutomaticRunStart(aui.threadListItem().getState().id)
    ) {
      runStartedHereRef.current = false;
      return;
    }
    runStartedHereRef.current = true;
    pinToBottom("instant");
  });
  useAuiEvent("thread.runEnd", () => {
    runEndAtRef.current = performance.now();
  });
  useAuiEvent("thread.initialize", () => {
    runStartedHereRef.current = false;
    pinToBottom("instant");
  });
  useAuiEvent("threadListItem.switchedTo", () => {
    runStartedHereRef.current = false;
    pinToBottom("instant");
  });

  const lastElRef = useRef<HTMLElement | null>(null);
  const ref = useCallback<RefCallback<HTMLElement>>(
    (el) => {
      if (cleanupRef.current) {
        cleanupRef.current();
        cleanupRef.current = null;
      }
      if (el) {
        const isRebind = lastElRef.current === el;
        lastElRef.current = el;
        cleanupRef.current = attach(el, isRebind);
      }
      // Keep lastElRef on null to spot a same-element rebind.
    },
    [attach],
  );

  const context = useMemo<AutoScrollContextValue>(
    () => ({
      scrollToBottom,
      getIsAtBottom,
      subscribe,
      detachFromBottom,
      adjustForContentInsertedAbove,
      notifyContentResized,
    }),
    [
      scrollToBottom,
      getIsAtBottom,
      subscribe,
      detachFromBottom,
      adjustForContentInsertedAbove,
      notifyContentResized,
    ],
  );

  return { ref, context };
}
