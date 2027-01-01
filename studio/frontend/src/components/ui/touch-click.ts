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

type Acting = Pick<Element, "tagName" | "getAttribute"> & { type?: string; form?: unknown };

/** The browser itself acts on a click here: a link opens, a form is sent, a label reaches its control. */
export function actsOnClick(element: Acting | null): boolean {
  switch (element?.tagName.toUpperCase()) {
    case "A":
      return element.getAttribute("href") !== null;
    case "BUTTON":
      return Boolean(element.form) && element.type !== "button";
    case "INPUT":
    case "LABEL":
    case "SUMMARY":
      return true;
    default:
      return false;
  }
}
