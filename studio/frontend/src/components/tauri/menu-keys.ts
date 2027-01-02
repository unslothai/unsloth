// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isImeComposing } from "@/features/settings/hooks/use-shortcut";
import { matchesBinding, parseBinding } from "@/features/settings/lib/keyboard-shortcuts";
import {
  shortcutOwningBinding,
  useKeyboardShortcutsStore,
} from "@/features/settings/stores/keyboard-shortcuts-store";

export const chordTaken = (chord: string) =>
  shortcutOwningBinding(useKeyboardShortcutsStore.getState().overrides, chord) !== null;

export function menuKeyPressed(event: KeyboardEvent, chord: string): boolean {
  if (event.defaultPrevented || event.repeat || isImeComposing(event)) return false;
  const binding = parseBinding(chord);
  return binding !== null && matchesBinding(binding, event) && !chordTaken(chord);
}

export const CLOSE_CHORD = "Mod+KeyW";
