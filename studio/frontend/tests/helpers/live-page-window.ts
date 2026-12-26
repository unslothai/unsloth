// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import vm from "node:vm";

type Listener = { type: string; run: (event: unknown) => void; capture: boolean };

/** Just enough of a browser for the scripts Studio puts in a live page, with a clock the test moves. */
export function pageWindow({ name = "", focused = false } = {}) {
  const sent: Record<string, unknown>[] = [];
  const listeners: Listener[] = [];
  const appended: { tagName: string; type?: string; textContent: string }[] = [];
  const timers = new Map<number, { at: number; every: number; run: () => void }>();
  let now = 0;
  let ids = 0;
  let windowName = name;
  let painted: ((time: number) => void)[] = [];
  let hasFocus = focused;

  const listen = (type: string, run: Listener["run"], options?: boolean | { capture?: boolean }) =>
    listeners.push({ type, run, capture: typeof options === "object" ? !!options.capture : !!options });
  const timer = (run: () => void, ms = 0, every = 0) => {
    ids += 1;
    timers.set(ids, { at: now + ms, every, run });
    return ids;
  };
  const element = (tagName: string) => ({
    tagName,
    textContent: "",
    style: { getPropertyValue: () => "", getPropertyPriority: () => "", setProperty() {}, removeProperty() {} },
    children: [],
    localName: tagName,
    scrollHeight: 100,
    clientHeight: 100,
    getBoundingClientRect: () => ({ top: 0, bottom: 100, height: 100 }),
    after(node: (typeof appended)[number]) {
      appended.push(node);
    },
  });
  class Element {
    scrollIntoView() {}
  }
  class HTMLElement extends Element {
    focused = 0;
    focus() {
      this.focused += 1;
    }
  }
  const parent = {
    postMessage: (message: object) => sent.push(JSON.parse(JSON.stringify(message))),
  };
  const colors = { textContent: "" };
  const root = element("html");
  const body = element("body");
  const context = vm.createContext({
    console,
    DOMException,
    TextEncoder,
    ErrorEvent: class {
      constructor(type: string, init: object) {
        Object.assign(this, { type }, init);
      }
    },
    crypto: { getRandomValues: (bytes: Uint8Array) => bytes },
    RTCPeerConnection: class {},
    parent,
    innerHeight: 400,
    performance: { now: () => now },
    getComputedStyle: () => ({ overflowY: "visible", paddingTop: "0px", paddingBottom: "0px" }),
    ResizeObserver: class {
      observe() {}
    },
    Element,
    HTMLElement,
    SVGElement: class extends Element {
      focus() {}
    },
    HTMLDialogElement: class extends HTMLElement {
      show() {}
      showModal() {}
    },
    addEventListener: listen,
    removeEventListener() {},
    dispatchEvent: (event: { type: string }) => emit(event.type, event),
    focus: () => {
      hasFocus = true;
    },
    setTimeout: (run: () => void, ms?: number) => timer(run, ms),
    setInterval: (run: () => void, ms?: number) => timer(run, ms, ms),
    clearTimeout: (id: number) => timers.delete(id),
    clearInterval: (id: number) => timers.delete(id),
    requestAnimationFrame: (run: (time: number) => void) => painted.push(run),
    cancelAnimationFrame() {},
    document: {
      currentScript: { previousElementSibling: colors, after: root.after },
      documentElement: root,
      body,
      createElement: element,
      querySelectorAll: () => [],
      hasFocus: () => hasFocus,
      addEventListener: listen,
    },
  });
  context.window = context;
  Object.defineProperty(context, "name", {
    configurable: true,
    enumerable: true,
    get: () => windowName,
    set: (value) => {
      windowName = String(value);
    },
  });

  function emit(type: string, fields: object = {}) {
    let stopped = false;
    const event = { type, isTrusted: true, composedPath: () => [], stopImmediatePropagation: () => (stopped = true) };
    const heard = listeners.filter((listener) => listener.type === type);
    for (const { run } of [...heard.filter((l) => l.capture), ...heard.filter((l) => !l.capture)]) {
      if (!stopped) run(Object.assign(event, fields));
    }
    return stopped;
  }

  return {
    run: (code: string) => vm.runInContext(code, context),
    emit,
    sent,
    /** What scripts put into the page. */
    appended,
    colors,
    /** A message from the frame around the page. */
    command: (fields: object) => emit("message", { source: parent, data: { type: "unsloth:live-command", ...fields } }),
    /** The sent events of one kind. */
    events: (event: string) => sent.filter((message) => message.event === event),
    get windowName() {
      return windowName;
    },
    blur() {
      hasFocus = false;
      emit("blur");
    },
    tick(ms: number) {
      const end = now + ms;
      for (;;) {
        const next = [...timers].filter(([, { at }]) => at <= end).sort(([, a], [, b]) => a.at - b.at)[0];
        if (!next) break;
        const [id, { at, every, run }] = next;
        now = at;
        if (every > 0) timers.set(id, { at: at + every, every, run });
        else timers.delete(id);
        run();
      }
      now = end;
    },
    paint(time = now) {
      const callbacks = painted;
      painted = [];
      for (const callback of callbacks) callback(time);
    },
  };
}
