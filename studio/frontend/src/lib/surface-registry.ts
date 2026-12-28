// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type Ref, type RefCallback, useMemo } from "react";

export const MODAL_SURFACE = "modal";
export const COMPOSER_SURFACE = ".aui-composer-input";
export const SIDEBAR_SURFACE = '[data-slot="sidebar"]';
export const FIND_SCOPE_SURFACE = "[data-find-scope]";

const surfaces = new Map<string, Map<Element, number>>();
let appRoot: Element | null = null;

/** Without this call every check reads the document. */
export function trustSurfaceRegistry(root: Element | null): void {
  appRoot = root;
}

export function registerSurface(key: string, element: Element): () => void {
  let elements = surfaces.get(key);
  if (!elements) {
    elements = new Map();
    surfaces.set(key, elements);
  }
  const held = elements;
  held.set(element, (held.get(element) ?? 0) + 1);
  let dropped = false;
  return () => {
    if (dropped) return;
    dropped = true;
    const left = (held.get(element) ?? 1) - 1;
    if (left > 0) held.set(element, left);
    else held.delete(element);
  };
}

function pushOutsideRoot(
  root: Element,
  selector: string,
  out: Set<Element>,
  firstOnly: boolean,
): void {
  let node: Element = root;
  for (
    let parent = node.parentElement;
    parent;
    node = parent, parent = parent.parentElement
  ) {
    if (parent.matches(selector)) {
      out.add(parent);
      if (firstOnly) return;
    }
    for (const sibling of parent.children) {
      if (sibling === node) continue;
      if (sibling.matches(selector)) {
        out.add(sibling);
        if (firstOnly) return;
      }
      if (firstOnly) {
        const hit = sibling.querySelector(selector);
        if (hit) {
          out.add(hit);
          return;
        }
      } else {
        for (const hit of sibling.querySelectorAll(selector)) out.add(hit);
      }
    }
  }
}

export function trackedSurfaces(
  key: string,
  selector: string,
  firstOnly = false,
): Element[] | null {
  if (typeof document === "undefined") return null;
  const root = appRoot;
  if (!root?.isConnected) return null;
  const out = new Set<Element>();
  for (const element of surfaces.get(key)?.keys() ?? []) {
    if (element.isConnected && element.matches(selector)) {
      out.add(element);
      if (firstOnly) return [element];
    }
  }
  pushOutsideRoot(root, selector, out, firstOnly);
  return [...out];
}

export function hasTrackedSurface(key: string, selector: string): boolean {
  if (typeof document === "undefined") return false;
  const found = trackedSurfaces(key, selector, true);
  return found ? found.length > 0 : document.querySelector(selector) !== null;
}

function attachRef<T>(ref: Ref<T> | undefined, value: T): () => void {
  if (typeof ref === "function") {
    const cleanup = ref(value);
    return typeof cleanup === "function" ? cleanup : () => ref(null);
  }
  if (ref && typeof ref === "object") {
    ref.current = value;
    return () => {
      ref.current = null;
    };
  }
  return () => undefined;
}

/** use-composed-ref drops cleanups: also undo on ref(null). */
function undoableRef<T>(attach: (element: T) => () => void): RefCallback<T> {
  let held: (() => void) | null = null;
  return (element: T | null) => {
    held?.();
    if (element === null) return;
    const detach = attach(element);
    const undo = () => {
      if (held !== undo) return;
      held = null;
      detach();
    };
    held = undo;
    return undo;
  };
}

export function useMergedRefs<T>(
  ...refs: (Ref<T> | undefined)[]
): RefCallback<T> {
  // biome-ignore lint/correctness/useExhaustiveDependencies: the refs are the dependencies.
  return useMemo(
    () =>
      undoableRef((element: T) => {
        const detach = refs.map((ref) => attachRef(ref, element));
        return () => {
          for (const undo of detach) undo();
        };
      }),
    refs,
  );
}

export function surfaceRef<T extends Element>(
  key: string,
  forwarded?: Ref<T>,
): RefCallback<T> {
  return undoableRef((element: T) => {
    const unregister = registerSurface(key, element);
    const detach = attachRef(forwarded, element);
    return () => {
      unregister();
      detach();
    };
  });
}

export function useSurfaceRef<T extends Element>(
  key: string,
  forwarded?: Ref<T>,
): RefCallback<T> {
  return useMemo(() => surfaceRef(key, forwarded), [key, forwarded]);
}
