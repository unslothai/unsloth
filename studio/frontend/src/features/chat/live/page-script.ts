// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Studio's own script in a live page. It runs before the page's code, as text inside the page, so
// nothing outside livePage() exists there.

export interface PageSetup {
  /** The saved progress. */
  data: Record<string, string>;
  /** The app's word for Close, on the box that stands in for alert(). */
  close: string;
  /** Without network access WebRTC goes too, because the policy doesn't cover it. */
  network: boolean;
}

function livePage({ data, close, network }: PageSetup) {
  const frame = window.parent;
  const colors = document.currentScript?.previousElementSibling;
  const post = (event: string, fields?: object) =>
    frame.postMessage({ type: "unsloth:live-event", event, ...fields }, "*");
  const clip = (value: unknown) => String(value ?? "").slice(0, 2048);

  /* ---- Errors, and addresses the policy blocked ---- */

  let errorsLeft = 100;
  let blockedLeft = 100;
  const postError = (message: unknown, stack: unknown, fields?: object) => {
    if (errorsLeft <= 0) return;
    errorsLeft -= 1;
    post("error", { message: clip(message), stack: clip(stack), line: 0, column: 0, ...fields });
  };
  addEventListener("error", ({ message, error, filename, lineno, colno }) => {
    // Not a fault: an observer changed what it observes, and the browser goes on in the next frame.
    if (/ResizeObserver loop/.test(message)) return;
    // A line in another file says nothing about the page's own. The address is one from build-page.ts.
    const own = /^(?:about:srcdoc|data:text\/javascript;charset=utf-8,|$)/.test(filename ?? "");
    postError(message || error?.message || "Script error", error?.stack, own ? { line: lineno || 0, column: colno || 0 } : {});
  });
  addEventListener("unhandledrejection", ({ reason }) => {
    let text = String(reason);
    if (reason instanceof Error) text = `${reason.name}: ${reason.message}`;
    else {
      try {
        text = typeof reason === "string" ? reason : (JSON.stringify(reason) ?? text);
      } catch {
        // It holds itself, or can't be written.
      }
      text = `Unhandled promise rejection: ${text}`;
    }
    postError(text, reason?.stack);
  });
  document.addEventListener(
    "securitypolicyviolation",
    ({ blockedURI, effectiveDirective }) => {
      if (blockedLeft <= 0) return;
      blockedLeft -= 1;
      post("blocked", { blockedURI: clip(blockedURI), effectiveDirective: clip(effectiveDirective) });
    },
    true,
  );

  /* ---- Progress ---- */

  // The window's name outlives a reload. The page gets another one, because "var name" in a script is it too.
  const KEPT = "unsloth-live:";
  const kept = window.name.startsWith(KEPT);
  const [local, session] = kept ? JSON.parse(window.name.slice(KEPT.length)) : [data, {}];
  const saved = new Map<string, string>(Object.entries(local));
  const unsaved = new Map<string, string>(Object.entries(session));
  const windowName = Object.getOwnPropertyDescriptor(window, "name");
  Object.defineProperty(window, "name", { value: "", writable: true, enumerable: true, configurable: true });
  // At once: Chromium takes the name along before it tells the page that it closes.
  const keep = () =>
    windowName?.set?.call(window, KEPT + JSON.stringify([Object.fromEntries(saved), Object.fromEntries(unsaved)]));

  let saving = 0;
  const save = () => {
    saving ||= window.setTimeout(() => {
      saving = 0;
      post("storage", { data: Object.fromEntries(saved) });
    }, 250);
  };
  if (kept) save();

  const storage = (items: Map<string, string>, limit: number, changed: () => void) => {
    const own = {
      get length() {
        return items.size;
      },
      key: (index: number) => [...items.keys()][index] ?? null,
      getItem: (key: string) => items.get(String(key)) ?? null,
      setItem: (key: string, value: string) => {
        const name = String(key);
        const before = items.get(name);
        items.set(name, String(value));
        if (limit > 0 && new TextEncoder().encode(JSON.stringify(Object.fromEntries(items))).length > limit) {
          if (before === undefined) items.delete(name);
          else items.set(name, before);
          throw new DOMException("The quota has been exceeded.", "QuotaExceededError");
        }
        if (before !== items.get(name)) changed();
      },
      removeItem: (key: string) => {
        if (items.delete(String(key))) changed();
      },
      clear: () => {
        if (items.size === 0) return;
        items.clear();
        changed();
      },
    };
    // Pages also write localStorage.best = 3 and list its keys.
    return new Proxy<object>(own, {
      get: (_, key) => (key in own ? Reflect.get(own, key) : items.get(key as string)),
      set: (_, key, value) => {
        own.setItem(key as string, value);
        return true;
      },
      has: (_, key) => key in own || items.has(key as string),
      deleteProperty: (_, key) => {
        own.removeItem(key as string);
        return true;
      },
      ownKeys: () => [...items.keys()],
      getOwnPropertyDescriptor: (_, key) =>
        items.has(key as string)
          ? { value: items.get(key as string), writable: true, enumerable: true, configurable: true }
          : undefined,
    });
  };
  const change = () => {
    keep();
    save();
  };
  Object.defineProperty(window, "localStorage", { value: storage(saved, 20_480, change), configurable: true });
  Object.defineProperty(window, "sessionStorage", { value: storage(unsaved, 0, keep), configurable: true });

  /* ---- Input: the chat keeps the wheel, swipes and the keyboard until the reader is in the page ---- */

  // After a reload by the page itself the reader is still in it.
  let inside = document.hasFocus();
  let locked = "";
  const guard = document.createElement("style");
  document.currentScript?.after(guard);
  const drawGuard = () => {
    // The first layer, because there "important" beats whatever the page says.
    guard.textContent = `@layer unsloth{*{touch-action:manipulation!important}${locked}}`;
    guard.media = inside ? "not all" : "all";
  };
  drawGuard();
  const focusWindow = window.focus.bind(window);
  const enter = () => {
    if (!inside) {
      inside = true;
      drawGuard();
    }
    // A page that cancels the click would leave the keyboard in the chat.
    if (!document.hasFocus()) focusWindow();
  };
  addEventListener("focus", enter);
  addEventListener("blur", () => {
    inside = false;
    drawGuard();
  });
  // A tap ends in a click, a swipe doesn't.
  addEventListener("click", (event) => event.isTrusted && enter(), true);
  for (const type of [
    ...["wheel", "mousewheel", "DOMMouseScroll", "touchstart", "touchmove", "touchend", "touchcancel"],
    ...["pointerdown", "pointermove", "pointerup", "pointercancel"],
  ]) {
    addEventListener(
      type,
      (event) => {
        const mouse = (event as PointerEvent).pointerType === "mouse";
        if (mouse && type === "pointerdown") enter();
        // Never cancelled, so the browser scrolls the chat.
        if (!mouse && !inside) event.stopImmediatePropagation();
      },
      { capture: true, passive: true },
    );
  }

  /** A page higher than its frame would scroll under the wheel, and the chat would stand still. */
  const lockScroll = () => {
    const root = document.documentElement;
    const high = root.scrollHeight > innerHeight + 1;
    if (high === (locked !== "")) return;
    // The window scrolls the way the body says, unless the root says something itself.
    const owner = document.body && getComputedStyle(root).overflowY === "visible" ? document.body : root;
    if (high && /hidden|clip/.test(getComputedStyle(owner).overflowY)) return;
    locked = high ? `html{scrollbar-gutter:stable!important}${owner.localName}{overflow-y:hidden!important}` : "";
    drawGuard();
  };

  for (const owner of [HTMLElement.prototype, SVGElement.prototype, window]) {
    const { focus } = owner;
    owner.focus = function (this: unknown, ...args: [FocusOptions?]) {
      if (inside) focus.apply((this ?? window) as never, args);
    };
  }
  for (const name of ["show", "showModal"] as const) {
    const open = HTMLDialogElement.prototype[name];
    HTMLDialogElement.prototype[name] = function () {
      // A dialog takes the keyboard as it opens, unless nothing in it can have it.
      const { inert } = this;
      this.inert ||= !inside;
      try {
        open.call(this);
      } finally {
        this.inert = inert;
      }
    };
  }
  const { scrollIntoView } = Element.prototype;
  Element.prototype.scrollIntoView = function (options) {
    if (inside) {
      scrollIntoView.call(this, options);
      return;
    }
    // The browser would scroll the chat along, so only boxes inside the page move.
    for (let box = this.parentElement; box; box = box.parentElement) {
      if (box.scrollHeight <= box.clientHeight || !/auto|scroll/.test(getComputedStyle(box).overflowY)) continue;
      const { top, bottom } = this.getBoundingClientRect();
      const around = box.getBoundingClientRect();
      if (top < around.top) box.scrollTop += top - around.top;
      else if (bottom > around.bottom) box.scrollTop += Math.min(top - around.top, bottom - around.bottom);
    }
  };

  /* ---- Links and forms ---- */

  addEventListener(
    "click",
    (event) => {
      const link = event
        .composedPath()
        .find((node): node is HTMLAnchorElement => node instanceof HTMLElement && node.matches("a[href],area[href]"));
      if (!link) return;
      const place = link.getAttribute("href")?.trim() ?? "";
      const target = link.getAttribute("target");
      if (!place.startsWith("#")) {
        // In a new window it would be ignored. Here the frame blocks it and says so.
        link.removeAttribute("target");
        return;
      }
      // The browser would look for the place at the frame's own address. New windows it ignores.
      link.target = "_blank";
      setTimeout(() => {
        if (target === null) link.removeAttribute("target");
        else link.target = target;
        if (!event.defaultPrevented) location.replace(`about:srcdoc${place}`);
      });
    },
    true,
  );

  // A form without an address would load the page again, or an address of Studio's. After the page's own
  // listeners, and not for one that closes its dialog.
  addEventListener("submit", (event) => {
    const says = (name: string) =>
      event.submitter?.getAttribute(`form${name}`) ?? (event.target as HTMLFormElement).getAttribute(name) ?? "";
    if (/^\s*(?:#|$)/.test(says("action")) && says("method").toLowerCase() !== "dialog") event.preventDefault();
  });

  /* ---- Dialogs, and text for the chat ---- */

  const texts: string[] = [];
  const showText = () => {
    const box = document.createElement("div");
    box.style.cssText =
      "all:initial;display:block;position:fixed;inset:0;margin:auto;width:fit-content;height:fit-content;" +
      "box-sizing:border-box;max-width:min(360px,calc(100% - 24px));max-height:calc(100% - 24px);overflow:auto;" +
      "padding:16px;border:1px solid var(--line);border-radius:12px;background:var(--surface);color:var(--ink);" +
      "font:15px/1.5 system-ui,sans-serif;z-index:2147483647";
    const inner = box.attachShadow({ mode: "closed" });
    const text = document.createElement("div");
    text.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere";
    text.setAttribute("role", "alert");
    text.textContent = texts[0];
    const button = document.createElement("button");
    button.style.cssText =
      "display:block;margin:12px 0 0 auto;padding:4px 12px;border:1px solid var(--line);border-radius:8px;" +
      "background:none;color:inherit;font:inherit;cursor:pointer";
    button.textContent = close;
    inner.append(text, button);
    const end = () => {
      removeEventListener("keydown", onKey, true);
      box.remove();
      texts.shift();
      if (texts.length > 0) showText();
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopImmediatePropagation();
      end();
    };
    button.addEventListener("click", end);
    addEventListener("keydown", onKey, true);
    // Outside the body, which many pages draw again as a whole.
    document.documentElement.append(box);
    box.popover = "manual";
    box.showPopover?.();
  };
  Object.assign(window, {
    alert: (text: unknown = "") => {
      // A loop would ask again in every frame.
      if (texts.length >= 20 || texts.includes(String(text))) return;
      if (texts.push(String(text)) === 1) showText();
    },
    confirm: () => true,
    prompt: () => {
      postError("prompt()", new Error("prompt()").stack, { kind: "prompt" });
      return null;
    },
    ask: (text: unknown) => post("ask", { text: String(text).slice(0, 2000) }),
  });

  /* ---- What the frame has to do without ---- */

  if (!network) {
    for (const name of ["RTCPeerConnection", "webkitRTCPeerConnection"]) Reflect.deleteProperty(window, name);
  }
  // Browsers leave it out where Studio is opened over plain http.
  if (window.crypto && !crypto.randomUUID) {
    crypto.randomUUID = () =>
      "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (digit) =>
        (Number(digit) ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (Number(digit) / 4)))).toString(16),
      ) as ReturnType<Crypto["randomUUID"]>;
  }

  /* ---- Animation frames, held while the page is hidden ---- */

  const nextFrame = window.requestAnimationFrame.bind(window);
  const waiting = new Map<number, FrameRequestCallback>();
  let held = false;
  let frames = 0;
  const run = (id: number) => {
    const asked = performance.now();
    nextFrame((time) => {
      const callback = waiting.get(id);
      if (held || !callback) return;
      waiting.delete(id);
      // The browser gives the time the frame was due, which can be before the page asked. Pages that
      // count from their start would then step back.
      callback(Math.max(time, asked));
    });
  };
  window.requestAnimationFrame = (callback) => {
    frames += 1;
    waiting.set(frames, callback);
    if (!held) run(frames);
    return frames;
  };
  window.cancelAnimationFrame = (id) => {
    waiting.delete(id);
  };

  addEventListener("message", (event) => {
    if (event.source !== frame || event.data?.type !== "unsloth:live-command") return;
    // The page's own listeners would take it for theirs.
    event.stopImmediatePropagation();
    const { theme, animation } = event.data;
    if (theme && colors) {
      const names = Object.entries(theme.colors).map(([name, value]) => `--${name}:${value}`);
      colors.textContent = `@layer unsloth{:root{color-scheme:${theme.scheme};${names.join(";")}}}`;
    }
    if (animation) {
      held = animation === "off";
      if (!held) for (const id of [...waiting.keys()]) run(id);
    }
  });

  /* ---- What it paints behind everything, for the frame around it ---- */

  const hexes = new Map<string, string | null>();
  /** Null for a colour that something shows through. */
  const hexOf = (color: string): string | null => {
    let hex = hexes.get(color);
    if (hex !== undefined) return hex;
    // The browser turns every way to write a colour into numbers.
    const pen = document.createElement("canvas").getContext("2d");
    if (!pen) return null;
    pen.fillStyle = color;
    pen.fillRect(0, 0, 1, 1);
    const [red, green, blue, alpha] = pen.getImageData(0, 0, 1, 1).data;
    hex = alpha < 230 ? null : `#${[red, green, blue].map((part) => part.toString(16).padStart(2, "0")).join("")}`;
    hexes.set(color, hex);
    return hex;
  };
  /** Its colour, or the first of its gradient. */
  const paintOf = (element: Element): string | null => {
    const { backgroundColor, backgroundImage } = getComputedStyle(element);
    const [first] = /\b(?:rgba?|(?:ok)?l(?:ab|ch)|color)\([^()]*\)/.exec(backgroundImage ?? "") ?? [];
    return (backgroundColor && hexOf(backgroundColor)) || (first ? hexOf(first) : null);
  };
  const edge = document.createElement("style");
  document.currentScript?.after(edge);
  let groundBefore: string | null = null;
  const sendGround = () => {
    const { documentElement: root, body } = document;
    if (!body) return;
    // Often a box in the body is the real background. The body's margin would stay around it.
    const box = [...body.children].find((child) => {
      const { width, height } = child.getBoundingClientRect();
      return height > 0 && width >= body.clientWidth - 1 && height >= body.clientHeight - 1 && paintOf(child);
    });
    edge.textContent = box ? "@layer unsloth{body{margin:0!important;background:none!important}}" : "";
    const color = paintOf(box ?? body) ?? paintOf(root);
    if (color === groundBefore) return;
    groundBefore = color;
    post("ground", { color });
  };

  /* ---- Height ---- */

  let sent = 0;
  let filled = false;
  let pausing = false;
  let loadedAt = Number.POSITIVE_INFINITY;
  let frameBefore = 0;
  let gapBefore = 0;
  let steps = 0;
  let sentBefore = 0;

  const send = (height: number) => {
    sent = height;
    post("height", { height: Math.min(height, 100_000) });
  };
  /** Without a height of its own, or with one that runs away from the frame, a page stays at this. */
  const fill = () => {
    filled = true;
    send(400);
  };
  /** The content's height, or null for a page that only fills its window. */
  const contentHeight = (): number | null => {
    const root = document.documentElement;
    const { body } = document;
    if (!body) return 0;
    const pictures = [...document.querySelectorAll("canvas,svg,video,img")]
      .map((picture) => ({ picture, before: picture.getBoundingClientRect().height }))
      .filter(({ before }) => before > innerHeight / 2);
    const own = root.style.getPropertyValue("height");
    const priority = root.style.getPropertyPriority("height");
    // At its natural height, because scrollHeight never drops below the frame. And as wide as without a
    // scroll bar: a picture that grows with the page would need the bar only because the bar is there.
    root.style.setProperty("height", "max-content", "important");
    root.style.setProperty("scrollbar-width", "none", "important");
    const { top, height } = root.getBoundingClientRect();
    const style = getComputedStyle(body);
    const cut = !locked && /hidden|clip/.test(style.overflowY);
    const content = cut ? height : Math.max(height, body.getBoundingClientRect().top - top + body.scrollHeight);
    const empty =
      body.clientHeight - Number.parseFloat(style.paddingTop) - Number.parseFloat(style.paddingBottom) < 1 &&
      content - height < 1;
    // A large picture that shrinks with the page, or lies outside it, has only the window's height.
    const fills = pictures.some(({ picture, before }) => {
      const now = picture.getBoundingClientRect();
      return now.height < before - 1 || now.bottom - top > content + 1;
    });
    root.style.removeProperty("scrollbar-width");
    if (own) root.style.setProperty("height", own, priority);
    else root.style.removeProperty("height");
    if (fills) return null;
    // A scroll bar at the bottom takes its own space.
    return empty ? 0 : Math.ceil(content - 0.05) + innerHeight - root.clientHeight;
  };
  const measure = () => {
    if (filled || pausing || innerHeight === 0 || loadedAt > performance.now()) return;
    const height = contentHeight();
    if (height === null) return fill();
    if (height === 0) {
      // What a page draws itself may take a moment.
      if (performance.now() - loadedAt > 1000) fill();
      return;
    }
    if (height === innerHeight) steps = 0;
    if (height === innerHeight || height === sent) return;
    const gap = height - innerHeight;
    steps = innerHeight !== frameBefore && Math.abs(gap) === Math.abs(gapBefore) ? steps + 1 : 0;
    frameBefore = innerHeight;
    gapBefore = gap;
    if (steps < 4) return send(height);
    // Each time the frame moved, the page did too. If it stands still now, it doesn't move by itself.
    pausing = true;
    setTimeout(() => {
      pausing = false;
      steps = 0;
      if (contentHeight() === height) fill();
      else measure();
    }, 200);
  };

  const watched = new WeakSet<Element>();
  const sizes = new ResizeObserver(measure);
  const watch = () => {
    for (const element of [document.documentElement, document.body, ...(document.body?.children ?? [])]) {
      if (!element || watched.has(element)) continue;
      watched.add(element);
      sizes.observe(element);
    }
  };
  addEventListener("resize", measure);

  /* ---- Signs of life ---- */

  const tick = () => {
    // From the start: a page that waits for a file from a slow server isn't stuck.
    post("alive");
    if (loadedAt === Number.POSITIVE_INFINITY) return;
    watch();
    // At the frame's limit the steps end. A page that ran up to it is at the same distance a second later.
    const ran = steps > 1 && sent !== innerHeight && sent === sentBefore;
    sentBefore = sent;
    if (ran && !filled && contentHeight() === sent) fill();
    else measure();
    lockScroll();
    sendGround();
  };
  const alive = window.setInterval(tick, 1000);
  // Some pages clear every timer there could be when they start again.
  for (const name of ["clearInterval", "clearTimeout"] as const) {
    const clear = window[name].bind(window);
    window[name] = (id) => {
      if (id !== alive) clear(id);
    };
  }
  const loaded = () => {
    if (loadedAt !== Number.POSITIVE_INFINITY) return;
    loadedAt = performance.now();
    // Before Studio shows it, or it would stand there at another height for a moment.
    sendGround();
    measure();
    post("loaded");
    nextFrame(() =>
      nextFrame(() => {
        watch();
        measure();
      }),
    );
  };
  addEventListener("load", loaded);
  // By now all its code has run. A picture from a slow server doesn't make it a stuck page.
  document.addEventListener("DOMContentLoaded", () => setTimeout(loaded, 3000));
}

export function pageScript(setup: PageSetup): string {
  return `(${livePage.toString()})(${JSON.stringify(setup).replace(/</g, "\\u003c")});`;
}
