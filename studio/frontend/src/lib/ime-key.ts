// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- pure helpers; the barrel would pull the whole chat in.
import {
  imeOwnsInputKeydown,
  inputImeHandlers,
  newInputImeState,
} from "../features/chat/utils/composer-preferences.ts";

const owned = new WeakSet<Event>();

/** Only one field has the focus, so one state serves the page. Capture: it has to see a key before the field does. */
export function watchImeKeys(page: EventTarget): void {
  const ime = newInputImeState();
  const { onFocus, onCompositionStart, onCompositionEnd, onKeyUp } = inputImeHandlers(ime);
  page.addEventListener("focusin", onFocus, true);
  page.addEventListener("focusout", onFocus, true);
  page.addEventListener("compositionstart", onCompositionStart, true);
  page.addEventListener("compositionend", onCompositionEnd, true);
  page.addEventListener("keyup", (event) => onKeyUp(event as KeyboardEvent), true);
  page.addEventListener(
    "keydown",
    (pressed) => {
      const event = pressed as KeyboardEvent;
      const { key, metaKey, ctrlKey, shiftKey, altKey, repeat, keyCode, timeStamp } = event;
      const press = { key, metaKey, ctrlKey, shiftKey, altKey, repeat, keyCode, timeStamp, nativeEvent: event };
      // An idle input method can mark every key 229: Escape and the arrows still belong to the field then.
      const nearWord = event.isComposing || ime.open || timeStamp - ime.endedAt < 500;
      const mine = imeOwnsInputKeydown(press, ime, { modifiedEnterSubmits: true });
      if (mine && !repeat && (nearWord || key === "Enter")) owned.add(event);
    },
    true,
  );
}

if (typeof document !== "undefined") watchImeKeys(document);

/** The key belongs to an input method, such as the Return that confirms a Chinese or Japanese word. Safari sends that one after the word has ended, so `isComposing` alone misses it. */
export const isImeKey = (event: { isComposing?: boolean }): boolean =>
  event.isComposing === true || owned.has(event as Event);
