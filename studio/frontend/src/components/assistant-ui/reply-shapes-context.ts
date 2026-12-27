// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, createContext, useContext, useReducer } from "react";
import type { DatedList, GalleryPicture } from "./reply-shapes";
import { useDetachThreadFromBottom } from "./use-intent-aware-autoscroll";

export type ReplyShapes = {
  messageId: string;
  shapes: boolean;
  timeline?: DatedList & { button: ReactNode };
  gallery?: readonly GalleryPicture[];
};

export const ReplyShapesContext = createContext<ReplyShapes | null>(null);

// Kept until the window closes, as a long chat removes rows and draws them again. The text is part of the key
// because Streamdown counts lines from the start of each block: most tables of a reply begin at the same one.
const chosen = new Set<string>();

export function useReplyChoice(
  choice: "written" | "chart",
  text: string,
): [on: boolean, set: (on: boolean) => void] {
  const messageId = useContext(ReplyShapesContext)?.messageId ?? "";
  const [, redraw] = useReducer((count: number) => count + 1, 0);
  const detachFromBottom = useDetachThreadFromBottom();
  const key = JSON.stringify([choice, messageId, text]);
  return [
    chosen.has(key),
    (on) => {
      // Only a finished reply has these buttons, so nothing is still being written here.
      if (on) {
        detachFromBottom();
        chosen.add(key);
      } else {
        chosen.delete(key);
      }
      redraw();
    },
  ];
}
