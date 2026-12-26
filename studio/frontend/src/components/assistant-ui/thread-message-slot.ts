// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ComponentType, type ReactElement, createElement } from "react";

export type ThreadMessageRole = "user" | "assistant" | "system";

export type ThreadMessageKind = "edit" | "user" | "assistant" | "none";

export function threadMessageKind(
  role: ThreadMessageRole,
  isEditing: boolean,
): ThreadMessageKind {
  if (isEditing) {
    return "edit";
  }
  if (role === "user") {
    return "user";
  }
  if (role === "assistant") {
    return "assistant";
  }
  return "none";
}

export function rendersAsRow(
  role: ThreadMessageRole,
  isEditing: boolean,
): boolean {
  return threadMessageKind(role, isEditing) !== "none";
}

/** A reused element lets React bail out. */
export function proplessSlot(Component: ComponentType): () => ReactElement {
  const element = createElement(Component);
  return () => element;
}
