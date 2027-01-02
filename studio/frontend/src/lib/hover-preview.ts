// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Hover previews: show a setting's effect while the pointer or focus rests on its value, then
// put the committed look back. Nothing is persisted and nothing re-renders React: a preview only
// touches the document's attributes, classes and CSS variables, which is what the app's styles
// already read. A short delay keeps a pointer sweeping across a menu from starting a repaint per
// item, and a newer intent always cancels an older one so moving between items never flickers.

import { useEffect, useMemo } from "react";

export type PreviewScheduler<T> = {
  /** Show `value` after the delay; replaces any pending show or revert. */
  preview: (value: T) => void;
  /** Put the committed look back after the delay; `immediate` for Esc and menu close. */
  revert: (immediate?: boolean) => void;
  /** The pointer or focus left `value`'s item: revert only if nothing newer is pending. */
  leave: (value: T) => void;
  /** Keep the current look and forget the preview, e.g. when a click commits the same value. */
  commit: () => void;
  /** Revert now and stop; for unmount. */
  dispose: () => void;
};

export function createPreviewScheduler<T>({
  delay,
  apply,
  revert,
}: {
  delay: number;
  apply: (value: T) => void;
  revert: () => void;
}): PreviewScheduler<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  // The value on screen right now, or null when the committed look is showing.
  let active: T | null = null;
  // The value a timer is about to show; a soft revert from the item just left must not cancel it.
  let pending: T | null = null;
  // Every call bumps this; a timer only runs while it is still the newest intent.
  let intent = 0;

  const clear = () => {
    if (timer !== undefined) {
      clearTimeout(timer);
      timer = undefined;
    }
  };
  const later = (run: () => void) => {
    const mine = ++intent;
    clear();
    timer = setTimeout(() => {
      timer = undefined;
      if (mine === intent) run();
    }, delay);
  };

  return {
    preview(value) {
      if (active !== null && active === value) {
        // Already showing it; a pending revert from the previous item must not win.
        clear();
        intent++;
        pending = null;
        return;
      }
      if (delay <= 0) {
        intent++;
        clear();
        pending = null;
        active = value;
        apply(value);
        return;
      }
      pending = value;
      later(() => {
        pending = null;
        active = value;
        apply(value);
      });
    },
    revert(immediate = false) {
      if (immediate || delay <= 0) {
        intent++;
        clear();
        pending = null;
        if (active !== null) {
          active = null;
          revert();
        }
        return;
      }
      pending = null;
      if (active === null && timer === undefined) return;
      later(() => {
        if (active === null) return;
        active = null;
        revert();
      });
    },
    leave(value) {
      // Moving from one item to the next fires leave before enter sometimes and after it other
      // times; a leave never cancels a preview that a newer item already owns.
      if (pending !== null) {
        if (pending !== value) return;
        // Left the same item before its preview appeared: nothing to put back.
        pending = null;
        intent++;
        clear();
        return;
      }
      if (active !== null && active !== value) return;
      if (active === null && timer === undefined) return;
      later(() => {
        if (active === null) return;
        active = null;
        revert();
      });
    },
    commit() {
      intent++;
      clear();
      pending = null;
      // The real setter applies the same look; restoring first would only flash the old one.
      active = null;
    },
    dispose() {
      intent++;
      clear();
      pending = null;
      if (active !== null) {
        active = null;
        revert();
      }
    },
  };
}

export type DomPreviewChange = {
  /** Attribute name -> value, or null to remove it. */
  attributes?: Record<string, string | null>;
  /** Class name -> whether it should be present. */
  classes?: Record<string, boolean>;
  /** CSS property (custom or standard) -> value, or null to remove it. */
  styles?: Record<string, string | null>;
};

type StyleSnapshot = { value: string; priority: string };

/** Applies a preview and returns the undo. Only the named attributes, classes and properties
 *  are touched, and each is put back exactly (including its absence). */
export function applyDomPreview(
  change: DomPreviewChange,
  root: HTMLElement = document.documentElement,
): () => void {
  const attributes: [string, string | null][] = [];
  for (const [name, value] of Object.entries(change.attributes ?? {})) {
    attributes.push([name, root.getAttribute(name)]);
    if (value === null) root.removeAttribute(name);
    else root.setAttribute(name, value);
  }
  const classes: [string, boolean][] = [];
  for (const [name, on] of Object.entries(change.classes ?? {})) {
    classes.push([name, root.classList.contains(name)]);
    root.classList.toggle(name, on);
  }
  const styles: [string, StyleSnapshot][] = [];
  for (const [name, value] of Object.entries(change.styles ?? {})) {
    const style = root.style;
    styles.push([
      name,
      {
        value: style.getPropertyValue(name),
        priority: style.getPropertyPriority(name),
      },
    ]);
    if (value === null) style.removeProperty(name);
    else style.setProperty(name, value);
  }
  return () => {
    for (const [name, value] of attributes) {
      if (value === null) root.removeAttribute(name);
      else root.setAttribute(name, value);
    }
    for (const [name, present] of classes) root.classList.toggle(name, present);
    for (const [name, snapshot] of styles) {
      const style = root.style;
      if (snapshot.value === "") style.removeProperty(name);
      else style.setProperty(name, snapshot.value, snapshot.priority);
    }
  };
}

export type HoverPreviewHandlers = {
  onPointerEnter: () => void;
  onPointerLeave: () => void;
  onFocus: () => void;
  onBlur: () => void;
};

/** One preview per group of values (a menu, a select): move between items without flicker.
 *  `apply` and `revert` must be stable (module functions or useCallback), or the scheduler resets. */
export function useHoverPreview<T>({
  apply,
  revert,
  delay = 60,
}: {
  apply: (value: T) => void;
  revert: () => void;
  delay?: number;
}): {
  preview: (value: T) => void;
  revert: (immediate?: boolean) => void;
  commit: () => void;
  handlers: (value: T) => HoverPreviewHandlers;
} {
  const scheduler = useMemo(
    () => createPreviewScheduler<T>({ delay, apply, revert }),
    [delay, apply, revert],
  );
  useEffect(() => () => scheduler.dispose(), [scheduler]);
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") scheduler.revert(true);
    };
    const onBlur = () => scheduler.revert(true);
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("blur", onBlur);
    };
  }, [scheduler]);
  return {
    preview: (value) => scheduler.preview(value),
    revert: (immediate) => scheduler.revert(immediate),
    commit: () => scheduler.commit(),
    handlers: (value) => ({
      onPointerEnter: () => scheduler.preview(value),
      onPointerLeave: () => scheduler.leave(value),
      // Only keyboard focus previews: a menu auto-focuses its first item when it opens, and
      // opening a menu must not change the look on its own.
      onFocus: () => {
        if (
          typeof document !== "undefined" &&
          document.activeElement?.matches(":focus-visible")
        ) {
          scheduler.preview(value);
        }
      },
      onBlur: () => scheduler.leave(value),
    }),
  };
}
