// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useCallback, useEffect } from "react";
import { useInDetachedChat } from "./runtime-provider";

const SIDE_CHAT = "[data-side-chat]";
// Portaled out of the chat that opened them, so they do not say which chat is in use.
const TRANSIENT =
  '[role="menu"], [role="listbox"], [data-radix-popper-content-wrapper]';

type Target = Pick<Element, "closest">;

/** The side chat in use after `target` takes focus or a press; null for the main chat. */
export function nextSideChat<T>(target: Target, current: T | null): T | null {
  const side = target.closest(SIDE_CHAT);
  if (side) return side as T;
  return target.closest(TRANSIENT) ? current : null;
}

let inUse: Element | null = null;
let listening = false;

function follow(event: Event): void {
  if (event.target instanceof Element)
    inUse = nextSideChat(event.target, inUse);
}

function listen(): void {
  if (listening) return;
  listening = true;
  document.addEventListener("focusin", follow, true);
  document.addEventListener("pointerdown", follow, true);
}

function sideChatInUse(): Element | null {
  // A closed panel or another tab leaves it off screen: chords are the main chat's again.
  return inUse?.isConnected && inUse.getClientRects().length > 0 ? inUse : null;
}

/** For useShortcut's `claims`: a chord acts on one chat, the side chat in use or else the main chat. */
export function useChatShortcutClaims(
  within: RefObject<Element | null>,
): () => boolean {
  const detached = useInDetachedChat();
  useEffect(listen, []);
  return useCallback(() => {
    const side = sideChatInUse();
    if (!detached) return side === null;
    return side !== null && within.current?.closest(SIDE_CHAT) === side;
  }, [detached, within]);
}
