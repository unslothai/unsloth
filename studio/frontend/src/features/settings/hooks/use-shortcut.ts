// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import {
  COMPOSER_SURFACE,
  FIND_SCOPE_SURFACE,
  SIDEBAR_SURFACE,
  trackedSurfaces,
} from "@/lib/surface-registry";
import { zoomTypedOffZoomKey } from "../../interface-zoom/lib/zoom-chords";
import {
  SHORTCUT_SLOTS,
  type ShortcutBinding,
  type ShortcutId,
  activationBelongsToFocus,
  formatBindingLabel,
  isMacPlatform,
  matchesBinding,
  parseBinding,
} from "../lib/keyboard-shortcuts";
import {
  resolveBinding,
  shortcutOwningBinding,
  useKeyboardShortcutsStore,
} from "../stores/keyboard-shortcuts-store";

export const COMPOSER_INPUT_SELECTOR = COMPOSER_SURFACE;

const TRACKED_SURFACE_SELECTORS: ReadonlySet<string> = new Set([
  COMPOSER_SURFACE,
  SIDEBAR_SURFACE,
  FIND_SCOPE_SURFACE,
]);

export function surfaceElements(selector: string): Element[] {
  const tracked = TRACKED_SURFACE_SELECTORS.has(selector)
    ? trackedSurfaces(selector, selector)
    : null;
  return tracked ?? [...document.querySelectorAll(selector)];
}

export function isTextEntryFocused(exceptFor?: string): boolean {
  if (typeof document === "undefined") return false;
  const el = document.activeElement as HTMLElement | null;
  const tag = el?.tagName;
  const typing =
    tag === "INPUT" || tag === "TEXTAREA" || Boolean(el?.isContentEditable);
  if (!typing) return false;
  return !(exceptFor && el?.matches(exceptFor) === true);
}

/** keyCode 229 covers Chromium's IME composing. */
export function isImeComposing(event: KeyboardEvent): boolean {
  return event.isComposing || event.keyCode === 229;
}

// Valid only within one listener pass.
let passAnswers: Map<string, boolean> | null = null;

function answerOncePerPass(key: string, compute: () => boolean): boolean {
  if (!passAnswers) return compute();
  const known = passAnswers.get(key);
  if (known !== undefined) return known;
  const answer = compute();
  passAnswers.set(key, answer);
  return answer;
}

export function isSurfaceInForeground(selector: string): boolean {
  if (typeof document === "undefined") return false;
  // Check every match: Compare keeps an inert base composer mounted.
  return answerOncePerPass(`foreground\0${selector}`, () =>
    surfaceElements(selector).some(
      (el) => !el.closest('[aria-hidden="true"], [inert]'),
    ),
  );
}

export function isSurfaceBackgrounded(selector: string): boolean {
  if (typeof document === "undefined") return false;
  return answerOncePerPass(`backgrounded\0${selector}`, () => {
    const found = surfaceElements(selector);
    return (
      found.length > 0 &&
      found.every((el) => el.closest('[aria-hidden="true"], [inert]') !== null)
    );
  });
}

export function typesInTextField(binding: ShortcutBinding): boolean {
  if (binding.mod || binding.ctrl || binding.alt) return false;
  if (binding.code === "Escape") return false;
  return !/^F([1-9]|1[0-9]|2[0-4])$/.test(binding.code);
}

export interface UseShortcutOptions {
  enabled?: boolean;
  skipInTextFields?: boolean;
  textFieldException?: string;
  repeats?: boolean;
  claims?: () => boolean;
}

export interface ShortcutTrigger {
  claims: () => boolean;
  run: () => void;
}

const triggers = new Map<ShortcutId, ShortcutTrigger[]>();
const triggerListeners = new Set<() => void>();
let notifyQueued = false;
function flushTriggerListeners(): void {
  notifyQueued = false;
  passAnswers = new Map();
  try {
    triggerListeners.forEach((listener) => listener());
  } finally {
    passAnswers = null;
  }
}
const notifyTriggerListeners = () => {
  if (notifyQueued) return;
  notifyQueued = true;
  queueMicrotask(flushTriggerListeners);
};

export function registerShortcutTrigger(
  id: ShortcutId,
  trigger: ShortcutTrigger,
): () => void {
  triggers.set(id, [...(triggers.get(id) ?? []), trigger]);
  notifyTriggerListeners();
  return () => {
    triggers.set(id, (triggers.get(id) ?? []).filter((t) => t !== trigger));
    notifyTriggerListeners();
  };
}

export function triggerShortcut(id: ShortcutId): boolean {
  const trigger = [...(triggers.get(id) ?? [])].reverse().find((t) => t.claims());
  trigger?.run();
  return trigger !== undefined;
}

let modalObserver: MutationObserver | null = null;
export function subscribeTriggers(listener: () => void, watchModals: boolean): () => void {
  triggerListeners.add(listener);
  if (watchModals && !modalObserver && typeof MutationObserver !== "undefined") {
    modalObserver = new MutationObserver(notifyTriggerListeners);
    modalObserver.observe(document.documentElement, {
      subtree: true,
      attributes: true,
      attributeFilter: ["aria-hidden", "inert"],
    });
    modalObserver.observe(document.body, { childList: true });
  }
  return () => {
    triggerListeners.delete(listener);
    if (triggerListeners.size === 0) {
      modalObserver?.disconnect();
      modalObserver = null;
    }
  };
}

export function useShortcutAvailable(id: ShortcutId, watchModals: boolean): boolean {
  const subscribe = useCallback(
    (listener: () => void) => subscribeTriggers(listener, watchModals),
    [watchModals],
  );
  return useSyncExternalStore(subscribe, () =>
    answerOncePerPass(`available\0${id}`, () =>
      (triggers.get(id) ?? []).some((t) => t.claims()),
    ),
  );
}

function useBindingValues(id: ShortcutId): string {
  return useKeyboardShortcutsStore((s) =>
    SHORTCUT_SLOTS.map(
      (slot) => resolveBinding(s.overrides, id, slot) ?? "",
    ).join("\0"),
  );
}

export function useShortcut(
  id: ShortcutId,
  handler: (event: KeyboardEvent) => void,
  options: UseShortcutOptions = {},
): void {
  const {
    enabled = true,
    skipInTextFields = false,
    textFieldException,
    repeats = false,
    claims,
  } = options;
  const values = useBindingValues(id);
  // A contested chord registers only for its owner, not by mount order.
  const ownedFlags = useKeyboardShortcutsStore((s) =>
    SHORTCUT_SLOTS.map((slot) => {
      const value = resolveBinding(s.overrides, id, slot);
      return value && shortcutOwningBinding(s.overrides, value) === id
        ? "1"
        : "0";
    }).join(""),
  );
  const bindings = useMemo(() => {
    const out: ShortcutBinding[] = [];
    values.split("\0").forEach((value, index) => {
      if (ownedFlags[index] !== "1") return;
      const parsed = parseBinding(value);
      if (parsed) out.push(parsed);
    });
    return out;
  }, [values, ownedFlags]);
  const latestRef = useRef({ handler, claims });
  latestRef.current = { handler, claims };

  // Register even with no chord bound: the menu still reaches the action.
  useEffect(() => {
    if (!enabled) return;
    return registerShortcutTrigger(id, {
      claims: () => latestRef.current.claims?.() !== false,
      run: () => latestRef.current.handler(new KeyboardEvent("keydown")),
    });
  }, [id, enabled]);

  useEffect(() => {
    if (bindings.length === 0 || !enabled) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      if (isImeComposing(event)) return;
      const hit = bindings.find((binding) => matchesBinding(binding, event));
      if (!hit) return;
      if (zoomTypedOffZoomKey(event, hit.code, isMacPlatform())) return;
      // Only chords that type nothing are exempt, or rebound Decline fires mid-edit.
      const exception = typesInTextField(hit) ? undefined : textFieldException;
      if (skipInTextFields && isTextEntryFocused(exception)) return;
      if (
        typeof document !== "undefined" &&
        activationBelongsToFocus(hit, document.activeElement)
      ) {
        return;
      }
      // An unclaimed chord must reach the browser untouched.
      if (latestRef.current.claims?.() === false) return;
      event.preventDefault();
      if (event.repeat && !repeats) return;
      latestRef.current.handler(event);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [bindings, enabled, skipInTextFields, textFieldException, repeats]);
}

export function useShortcutLabel(id: ShortcutId): string | null {
  const value = useKeyboardShortcutsStore((s) =>
    resolveBinding(s.overrides, id),
  );
  return useMemo(() => {
    const binding = parseBinding(value);
    return binding ? formatBindingLabel(binding) : null;
  }, [value]);
}

export function useShortcutLabels(id: ShortcutId): string[] {
  const values = useBindingValues(id);
  return useMemo(
    () =>
      values
        .split("\0")
        .map((value) => parseBinding(value))
        .filter((binding): binding is ShortcutBinding => binding !== null)
        .map((binding) => formatBindingLabel(binding)),
    [values],
  );
}
