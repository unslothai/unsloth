// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, createContext, useContext, useReducer } from "react";
import type { DatedList, GalleryPicture } from "./reply-shapes";

export type ReplyShapes = {
  messageId: string;
  /** Figures, timelines and galleries. Charts are allowed wherever there is a context. */
  shapes: boolean;
  /** The timeline around a block, with the button that its first item holds. */
  timeline?: DatedList & { button: ReactNode };
  /** The pictures of the gallery around an image. */
  gallery?: readonly GalleryPicture[];
};

// Empty by default: READMEs and previews draw tables too.
export const ReplyShapesContext = createContext<ReplyShapes | null>(null);

// Kept until the window closes, as a long chat removes rows and draws them again. The text is part of the key
// because Streamdown counts lines from the start of each block: most tables of a reply begin at the same one.
const chosen = new Set<string>();

/** What the reader switched on for one table, list or paragraph of a reply. */
export function useReplyChoice(
  choice: "written" | "chart",
  text: string,
): [on: boolean, set: (on: boolean) => void] {
  const messageId = useContext(ReplyShapesContext)?.messageId ?? "";
  const [, redraw] = useReducer((count: number) => count + 1, 0);
  const key = JSON.stringify([choice, messageId, text]);
  return [
    chosen.has(key),
    (on) => {
      if (on) chosen.add(key);
      else chosen.delete(key);
      redraw();
    },
  ];
}
