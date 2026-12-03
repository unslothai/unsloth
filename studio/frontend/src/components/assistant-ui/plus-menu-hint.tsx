// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Popover,
  PopoverAnchor,
  PopoverContent,
} from "@/components/ui/popover";
import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
} from "@/features/auth";
import {
  PLUS_MENU_HINT_PREFIX,
  type PlusMenuHintState,
  createPlusMenuHintLifecycle,
  readPlusMenuHintFrom,
} from "@/features/chat/plus-menu-hint-state";
import { browserAccountKey } from "@/lib/account-transition";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { FileSearchIcon } from "@/lib/hugeicons-derived";
import {
  Attachment01Icon,
  Cancel01Icon,
  Cursor02Icon,
  Scroll01Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type FC,
  type RefObject,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

const SHOW_DELAY_MS = 600;

// The + menu's own items, minus Search and Tools (already composer pills).
const FEATURES = [
  { icon: Attachment01Icon, label: "Add files" },
  { icon: FileSearchIcon, label: "Chat with files" },
  { icon: Scroll01Icon, label: "Skills" },
  { icon: Telescope02Icon, label: "Deep research" },
  { icon: CursorInWindowIcon, label: "Browser use" },
  { icon: Cursor02Icon, label: "Computer use" },
] as const;

const listeners = new Set<() => void>();

function hintKey(): string {
  return PLUS_MENU_HINT_PREFIX + browserAccountKey();
}

function notify(): void {
  for (const listener of listeners) {
    listener();
  }
}

const lifecycle = createPlusMenuHintLifecycle({
  read: () => readPlusMenuHintFrom(() => localStorage, hintKey),
  write: (value) => {
    try {
      localStorage.setItem(hintKey(), value);
    } catch {
      // storage unavailable
    }
  },
});

export function armPlusMenuHint(): void {
  lifecycle.arm();
  notify();
}

export function markPlusMenuHintShown(): void {
  lifecycle.shown();
  notify();
}

export function finishPlusMenuHint(): void {
  lifecycle.finish();
  notify();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (event: StorageEvent) => {
    if (event.key === null || event.key.startsWith(PLUS_MENU_HINT_PREFIX)) {
      listener();
    }
  };
  const onAccount = () => {
    lifecycle.reset();
    listener();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(AUTH_SESSION_STORED_EVENT, onAccount);
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, onAccount);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(AUTH_SESSION_STORED_EVENT, onAccount);
    window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, onAccount);
  };
}

export function usePlusMenuHintState(): PlusMenuHintState {
  return useSyncExternalStore(subscribe, lifecycle.state, () => "done");
}

/** Marks the hint seen when it first appears, and ends it the moment it leaves the screen. */
export function usePlusMenuHintOnce(shown: boolean): void {
  const wasShown = useRef(false);
  useEffect(() => {
    if (shown) {
      wasShown.current = true;
      markPlusMenuHintShown();
    } else if (wasShown.current) {
      wasShown.current = false;
      finishPlusMenuHint();
    }
  }, [shown]);
  useEffect(
    () => () => {
      if (wasShown.current) finishPlusMenuHint();
    },
    [],
  );
}

/** A beat after the picker closes, so the two never read as one forced sequence. */
export function useDelayedShow(eligible: boolean): boolean {
  const [shown, setShown] = useState(false);
  useEffect(() => {
    if (!eligible) {
      setShown(false);
      return;
    }
    const timer = setTimeout(() => setShown(true), SHOW_DELAY_MS);
    return () => clearTimeout(timer);
  }, [eligible]);
  return eligible && shown;
}

// Whether the hint is on screen, for the welcome card under the composer. A `body:has()` would
// restyle the whole thread on every change (tests/has-subject-after.test.ts).
let hintOnScreen = false;
const onScreenListeners = new Set<() => void>();

function setHintOnScreen(next: boolean): void {
  if (hintOnScreen === next) return;
  hintOnScreen = next;
  for (const listener of onScreenListeners) listener();
}

export function useReportPlusMenuHint(shown: boolean): void {
  useEffect(() => {
    setHintOnScreen(shown);
    return () => setHintOnScreen(false);
  }, [shown]);
}

export function usePlusMenuHintOnScreen(): boolean {
  return useSyncExternalStore(
    (listener) => {
      onScreenListeners.add(listener);
      return () => onScreenListeners.delete(listener);
    },
    () => hintOnScreen,
    () => false,
  );
}

// Anchored by ref, not by wrapping: a wrapper would relabel the + button's dropdown-menu-trigger slot.
export const PlusMenuHint: FC<{
  open: boolean;
  side: "top" | "bottom";
  anchorRef: RefObject<HTMLButtonElement | null>;
}> = ({ open, side, anchorRef }) => (
  <Popover open={open}>
    <PopoverAnchor virtualRef={anchorRef as RefObject<HTMLButtonElement>} />
    <PopoverContent
      side={side}
      align="start"
      sideOffset={8}
      aria-label="More under +"
      data-plus-menu-hint=""
      // Typing goes on in the composer: never take focus, and outside clicks leave it up.
      onOpenAutoFocus={(event) => event.preventDefault()}
      onInteractOutside={(event) => event.preventDefault()}
      onEscapeKeyDown={finishPlusMenuHint}
      className="relative w-[calc(300px*var(--ui-space-scale,1))] gap-2.5 py-3 pr-9 pl-4"
    >
      <p className="font-medium text-foreground text-sm">More under +</p>
      <ul className="grid grid-cols-2 gap-x-3 gap-y-2">
        {FEATURES.map((feature) => (
          <li
            key={feature.label}
            className="flex items-center gap-2 text-muted-foreground text-xs"
          >
            <HugeiconsIcon
              icon={feature.icon}
              strokeWidth={2}
              className="size-[calc(14px*var(--ui-space-scale,1))] shrink-0 text-foreground"
            />
            {feature.label}
          </li>
        ))}
      </ul>
      <button
        type="button"
        onClick={finishPlusMenuHint}
        aria-label="Dismiss"
        className="absolute top-2 right-2 flex size-6 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted-foreground/15 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <HugeiconsIcon
          icon={Cancel01Icon}
          strokeWidth={2.25}
          className="size-3"
        />
      </button>
    </PopoverContent>
  </Popover>
);
