// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useCallback, useEffect } from "react";
import { useInDetachedChat } from "./runtime-provider";

const PANE = "[data-main-chat-pane], [data-split-chat-pane]";
const SIDE_CHAT = "[data-side-chat]";
const TRANSIENT =
  '[role="menu"], [role="listbox"], [data-radix-popper-content-wrapper]';

type Target = Pick<Element, "closest">;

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
  return inUse?.isConnected && inUse.getClientRects().length > 0 ? inUse : null;
}

export function useChatShortcutClaims(
  within: RefObject<Element | null>,
): () => boolean {
  const detached = useInDetachedChat();
  useEffect(listen, []);
  return useCallback(() => {
    const side = sideChatInUse();
    if (detached) return side !== null && within.current?.closest(SIDE_CHAT) === side;
    const focused = document.activeElement?.closest(PANE);
    return side === null && (!focused || within.current?.closest(PANE) === focused);
  }, [detached, within]);
}
