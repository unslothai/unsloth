// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type * as React from "react";

/** Keyboard clicks give "". */
export function isTouchClick(event: React.MouseEvent): boolean {
  const pointerType = (event.nativeEvent as Partial<PointerEvent>).pointerType;
  if (typeof pointerType === "string") return pointerType === "touch";
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(pointer: coarse)").matches
  );
}

export function opensPopup(element: Pick<Element, "getAttribute"> | null): boolean {
  const popup = element?.getAttribute("aria-haspopup");
  return popup != null && popup !== "false";
}

type Acting = Pick<Element, "tagName" | "getAttribute" | "contains" | "closest"> & {
  type?: string;
  form?: unknown;
  control?: Element | null;
};

/** A click here does more than its own handler: a link opens, a form is sent, a Radix menu item is chosen. */
export function actsOnClick(element: Acting | null): boolean {
  // The trigger can be text inside the item: a prevented click still bubbles to it.
  if (element?.closest('button, [role^="menuitem"]')?.matches('[role^="menuitem"]')) return true;
  switch (element?.tagName.toUpperCase()) {
    case "A":
      return element.getAttribute("href") !== null;
    case "BUTTON":
      return Boolean(element.form) && element.type !== "button";
    case "LABEL":
      // A label beside its control may be there for its help tooltip, as in auto-compact-control.
      return Boolean(element.control && element.contains(element.control));
    case "INPUT":
    case "SUMMARY":
      return true;
    default:
      return false;
  }
}
