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
  readPlusMenuHint,
} from "@/features/chat/plus-menu-hint-state";
import { browserAccountKey } from "@/lib/account-transition";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type FC,
  type ReactNode,
  useEffect,
  useState,
  useSyncExternalStore,
} from "react";

const SHOW_DELAY_MS = 600;

const listeners = new Set<() => void>();

function hintKey(): string {
  return PLUS_MENU_HINT_PREFIX + browserAccountKey();
}

function readState(): PlusMenuHintState {
  return readPlusMenuHint(localStorage, hintKey());
}

function write(value: "pending" | "done"): void {
  try {
    localStorage.setItem(hintKey(), value);
  } catch {
    // storage unavailable
  }
  for (const listener of listeners) {
    listener();
  }
}

/** Onboarding arms it once; a user who already saw it through is never re-armed. */
export function armPlusMenuHint(): void {
  if (readState() === null) write("pending");
}

export function finishPlusMenuHint(): void {
  if (readState() === "pending") write("done");
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (event: StorageEvent) => {
    if (event.key === null || event.key.startsWith(PLUS_MENU_HINT_PREFIX)) {
      listener();
    }
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(AUTH_SESSION_STORED_EVENT, listener);
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, listener);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(AUTH_SESSION_STORED_EVENT, listener);
    window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, listener);
  };
}

export function usePlusMenuHintState(): PlusMenuHintState {
  return useSyncExternalStore(subscribe, readState, () => "done");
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

export const PlusMenuHint: FC<{
  open: boolean;
  side: "top" | "bottom";
  children: ReactNode;
}> = ({ open, side, children }) => (
  <Popover open={open}>
    <PopoverAnchor asChild={true}>{children}</PopoverAnchor>
    <PopoverContent
      side={side}
      align="start"
      sideOffset={8}
      aria-label="Tools, files and more"
      data-plus-menu-hint=""
      // Typing goes on in the composer: never take focus, and outside clicks leave it up.
      onOpenAutoFocus={(event) => event.preventDefault()}
      onInteractOutside={(event) => event.preventDefault()}
      onEscapeKeyDown={finishPlusMenuHint}
      className="relative w-[calc(260px*var(--ui-space-scale,1))] gap-1 py-3 pr-9 pl-4"
    >
      <p className="font-medium text-foreground text-sm">
        Tools, files and more
      </p>
      <p className="text-muted-foreground text-xs leading-relaxed">
        Click + to add files, search the web, run tools or start deep research.
      </p>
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
