// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */

export type Props = Record<string, any>;
export type Element = { type: unknown; props: Props; key?: string };
type Hook = { value?: any; deps?: unknown[]; cleanup?: () => void };

let hooks: Hook[] = [];
let cursor = 0;
let effects: Array<() => void> = [];
const hook = (init: () => any): Hook => (hooks[cursor++] ??= { value: init() });
const changed = (slot: Hook, deps?: unknown[]) => {
  const same = slot.deps && deps?.every((dep, i) => Object.is(dep, slot.deps![i]));
  slot.deps = deps;
  return !same;
};
const effect = (run: () => any, deps?: unknown[]) => {
  const slot = hook(() => undefined);
  if (!changed(slot, deps)) return;
  effects.push(() => {
    slot.cleanup?.();
    slot.cleanup = run();
  });
};
const memo = (make: () => any, deps?: unknown[]) => {
  const slot = hook(() => undefined);
  if (changed(slot, deps)) slot.value = make();
  return slot.value;
};
export const react = {
  memo: (component: unknown) => component,
  useState: (init: any) => {
    const slot = hook(() => (typeof init === "function" ? init() : init));
    return [slot.value, (next: any) => (slot.value = typeof next === "function" ? next(slot.value) : next)];
  },
  useRef: (init: unknown) => hook(() => ({ current: init })).value,
  useContext: () => undefined,
  useId: () => `id${cursor}`,
  useEffectEvent: (handler: unknown) => handler,
  useEffect: effect,
  useLayoutEffect: effect,
  useMemo: memo,
  useCallback: (callback: unknown, deps?: unknown[]) => memo(() => callback, deps),
  useSyncExternalStore: (_subscribe: unknown, read: () => unknown) => read(),
};

export function zustandCreate(init: (set: any, get: any) => any) {
  let state: any;
  const set = (patch: any, replace = false) => {
    const next = typeof patch === "function" ? patch(state) : patch;
    state = replace ? next : { ...state, ...next };
  };
  state = init(set, () => state);
  return Object.assign((select: any) => select(state), { getState: () => state, setState: set });
}

export const jsxRuntime = {
  jsx: (type: unknown, props: Props, key?: string) => ({ type, props, key }),
  jsxs: (type: unknown, props: Props, key?: string) => ({ type, props, key }),
  Fragment: "Fragment",
};

const textOf = (node: any): string =>
  Array.isArray(node) ? node.map(textOf).join("") : typeof node === "string" ? node : textOf(node?.props?.children ?? "");

export function open(component: (props: Props) => unknown, props: () => Props = () => ({})) {
  const instances = new Map<string, Hook[]>();
  const found: Element[] = [];
  const walk = (node: any, path: string, live: Set<string>): void => {
    if (Array.isArray(node)) return node.forEach((child, i) => walk(child, `${path}.${i}`, live));
    if (!node?.type) return;
    if (typeof node.type === "function") {
      const id = `${path}<${node.type.name}:${node.key ?? ""}>`;
      live.add(id);
      if (!instances.has(id)) instances.set(id, []);
      hooks = instances.get(id)!;
      cursor = 0;
      return walk(node.type(node.props), id, live);
    }
    found.push(node);
    for (const [name, value] of Object.entries(node.props)) walk(value, `${path}.${name}`, live);
  };
  const close = (keep: Set<string>) => {
    for (const [id, slots] of instances) {
      if (keep.has(id)) continue;
      for (const slot of slots) slot.cleanup?.();
      instances.delete(id);
    }
  };
  const settle = async () => {
    for (let i = 0; i < 4; i++) {
      found.length = 0;
      const live = new Set<string>();
      walk({ type: component, props: props() }, "root", live);
      close(live);
      const run = effects;
      effects = [];
      for (const start of run) start();
      await new Promise((done) => setImmediate(done));
    }
  };
  const buttons = (label: string) =>
    found.filter((e) => (e.type === "Button" || e.type === "AlertDialogAction") && textOf(e.props.children) === label);
  const find = (type: string, match: Props = {}) =>
    found.filter((e) => e.type === type && Object.entries(match).every(([name, value]) => e.props[name] === value));
  return {
    settle,
    close: () => close(new Set()),
    find,
    text: (nth = 0) => find("Textarea")[nth].props.value as string,
    type: async (value: string, nth = 0) => {
      const target = { value, selectionStart: value.length };
      find("Textarea")[nth].props.onChange({ target });
      await settle();
    },
    has: (label: string) => buttons(label).length > 0,
    enabled: (label: string) => !buttons(label)[0].props.disabled,
    click: async (label: string, nth = 0) => {
      buttons(label)[nth].props.onClick();
      await settle();
    },
  };
}
